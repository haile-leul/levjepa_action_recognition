"""Exact but faster block-causal attention for the frozen encoder.

The released code masks a full N x N attention, which rules out PyTorch's flash
kernel and computes the half that the mask discards. Here each frame's queries
attend, without a mask, to exactly the tokens they may see: their own and
earlier frames. The CLS attends to everything; no patch attends to the CLS.
Only the speed changes, not the model (see check() below).

    python -m src.train_old.fast_attention
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F


def _forward(self, x, T=None, H_patches=None, W_patches=None, token_ids=None, attn_mask=None):
    assert token_ids is None and self.has_cls_token
    b, n, c = x.shape
    q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    s = H_patches * W_patches
    pos = self.separate_positions(torch.arange(T * s, device=x.device), H_patches, W_patches)
    qp, kp = self._apply_rope(q[:, :, 1:], k[:, :, 1:], pos)
    qp, kp, vp = qp.to(v.dtype), kp.to(v.dtype), v[:, :, 1:]
    out = [F.scaled_dot_product_attention(q[:, :, :1], torch.cat([k[:, :, :1], kp], 2), v)]
    for t in range(T):
        end = (t + 1) * s
        out.append(F.scaled_dot_product_attention(qp[:, :, t * s:end], kp[:, :, :end], vp[:, :, :end]))
    return self.proj(torch.cat(out, 2).transpose(1, 2).reshape(b, n, c)), None


def speed_up(encoder):
    """Patch a block-causal VisionTransformer in place."""
    assert encoder.attn_mode == "block_causal"
    for block in encoder.blocks:
        block.attn.forward = types.MethodType(_forward, block.attn)
    return encoder


def check():
    import time
    from src.models.backbone import LeVJEPABackbone
    from src.train_old.data import CFG, MODEL_CFG, VideoView, videos
    ds = VideoView(videos("val")[:8], CFG["views"]["squash224"])
    x = torch.stack([ds[i][0] for i in range(8)]).cuda().float().permute(0, 2, 1, 3, 4)
    enc = LeVJEPABackbone.from_config(MODEL_CFG).cuda().model.encoder

    def run(name):
        for b in enc.blocks:
            b.forward = torch.compile(type(b).forward.__get__(b))
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            y = enc(x); torch.cuda.synchronize(); t = time.time()
            for _ in range(4): enc(x.repeat(2, 1, 1, 1, 1))
            torch.cuda.synchronize()
        print(f"{name}: {64 / (time.time() - t):.1f} clips/s", flush=True)
        return y.float()

    with torch.no_grad():
        ref32 = enc(x[:2])
    slow = run("original"); speed_up(enc); fast = run("fast")
    with torch.no_grad():
        fast32 = enc(x[:2])
    c = torch.nn.functional.cosine_similarity
    print("lowest token cosine, float32:", c(ref32, fast32, dim=-1).min().item())
    print("lowest token cosine, bf16 fast vs bf16 original:", c(slow, fast, dim=-1).min().item())


if __name__ == "__main__":
    check()
