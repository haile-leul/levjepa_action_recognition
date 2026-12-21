"""Run the frozen backbone once over every clip variant and cache the features.

    python -m src.explore.extract train val blocks ucf

Variants of a clip (all have 16 frames):
    fwd, rev         as in the rest of the repo, and the same frames flipped in time
    full, fullrev    16 frames spread over the whole video instead of the middle 2.6 s
    shuffle          random frame order (different for every video)
    static           middle frame repeated 16 times
    hflip, revhflip  mirrored left-right, without / with time reversal
    shift            same video, window moved by 0.5 s: a change that should not matter
    blockrevW        blocks of W frames in reverse order, each played forwards
    localrevW        blocks of W frames in the right order, each played backwards

Cached per variant: cls (D), frames (16, D) = patch tokens averaged per frame,
and for fwd / rev also layers (24, D) = CLS after every block.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.video import normalize, read_video, resize_crop, sample_frame_indices, stride_for_fps
from src.explore import common as C
from src.models.backbone import LeVJEPABackbone

BLOCKS = [f"{k}{w}" for k in ("blockrev", "localrev") for w in (2, 4, 8)]
JOBS = {
    "train": (lambda: C.ssv2_videos("train"), ["fwd", "rev", "full", "fullrev"]),
    "val": (lambda: C.ssv2_videos("val"),
            ["fwd", "rev", "full", "fullrev", "shuffle", "static", "hflip", "revhflip", "shift"]),
    "blocks": (lambda: [v for v in C.ssv2_videos("val") if v[1] in C.focus_classes()], BLOCKS),
    "ucf": (C.ucf_videos, ["fwd", "rev"]),
}


class Clips(Dataset):
    def __init__(self, videos, variants):
        self.videos, self.variants = videos, variants

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        path, label = self.videos[i]
        frames, fps = read_video(path)
        n, m = len(frames), C.MODEL_CFG
        stride = stride_for_fps(fps, m["target_fps"])
        prep = lambda idx: normalize(resize_crop(frames[idx], m["image_size"]), m["mean"], m["std"])

        idx = sample_frame_indices(n, C.T, stride)
        clips, shifted = {"mid": prep(idx)}, 0
        if "full" in self.variants:
            clips["whole"] = prep(sample_frame_indices(n, C.T, None))
        if "shift" in self.variants:
            shifted = max(0, min(C.CFG["shift_frames"], n - 1 - int(idx[-1])))
            clips["shift"] = prep(idx + shifted)
        return clips, label, n, shifted, np.random.default_rng(i).permutation(C.T)


def make_variant(v: str, clips: dict, perm: torch.Tensor) -> torch.Tensor:
    """Build one variant of a (B, T, C, H, W) batch."""
    mid = clips["mid"]
    if v == "fwd": return mid
    if v == "rev": return mid.flip(1)
    if v == "full": return clips["whole"]
    if v == "fullrev": return clips["whole"].flip(1)
    if v == "shuffle": return mid[torch.arange(len(mid))[:, None], perm]
    if v == "static": return mid[:, C.T // 2, None].expand_as(mid)
    if v == "hflip": return mid.flip(-1)
    if v == "revhflip": return mid.flip(1).flip(-1)
    if v == "shift": return clips["shift"]
    if v.startswith("blockrev"): return mid[:, C.block_reverse(int(v[8:])).copy()]
    if v.startswith("localrev"): return mid[:, C.local_reverse(int(v[8:])).copy()]
    raise ValueError(v)


def extract(name: str, backbone, limit: int | None = None):
    get_videos, variants = JOBS[name]
    videos = get_videos()
    if limit:
        videos = videos[:: max(1, len(videos) // limit)][:limit]
    bs = C.CFG["batch_size"]
    loader = DataLoader(Clips(videos, variants), batch_size=bs, num_workers=C.CFG["num_workers"],
                        pin_memory=True, prefetch_factor=2)
    layer_cls: list[torch.Tensor] = []
    hooks = [b.register_forward_hook(
        lambda _m, _i, o: layer_cls.append((o[0] if isinstance(o, tuple) else o)[:, 0].float()))
        for b in backbone.model.encoder.blocks]

    store: dict[str, list] = {"labels": [], "num_source_frames": [], "shifted": []}
    t0 = time.time()
    for step, (clips, label, n, shifted, perm) in enumerate(loader):
        store["labels"].append(label.numpy())
        store["num_source_frames"].append(n.numpy())
        store["shifted"].append(shifted.numpy())
        clips = {k: x.cuda(non_blocking=True) for k, x in clips.items()}
        for v in variants:
            layer_cls.clear()
            with torch.autocast("cuda", torch.bfloat16):
                out = backbone(make_variant(v, clips, perm))
            feats = {"cls": out.cls, "frames": out.patches.float().mean(dim=(2, 3))}
            if v in ("fwd", "rev"):
                feats["layers"] = torch.stack(layer_cls, 1)
            for k, f in feats.items():
                store.setdefault(f"{v}/{k}", []).append(f.float().cpu().numpy().astype(np.float32 if k == "cls" else np.float16))
        if step % 20 == 0:
            done = (step + 1) * bs
            print(f"{name}: {done}/{len(videos)} videos, {done * len(variants) / (time.time() - t0):.1f} clips/s", flush=True)
    for h in hooks:
        h.remove()
    C.FEATURES.mkdir(parents=True, exist_ok=True)
    out_name = name + ("_test" if limit else "")
    np.savez(C.FEATURES / f"{out_name}.npz", paths=np.array([v[0] for v in videos]),
             **{k: np.concatenate(v) for k, v in store.items()})
    print(f"{name}: wrote {out_name}.npz in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    limit = None
    args = sys.argv[1:]
    if args and args[0] == "--limit":
        limit, args = int(args[1]), args[2:]
    backbone = LeVJEPABackbone.from_config(C.MODEL_CFG).to("cuda")
    for block in backbone.model.encoder.blocks:
        block.forward = torch.compile(block.forward)     # about 25% faster, same output
    for job in args or JOBS:
        extract(job, backbone, limit)
