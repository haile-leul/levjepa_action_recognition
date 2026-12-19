"""Classification heads on frozen LeVJEPA tokens, (B, L, T, h, w, D) -> (B, classes).

    linear     linear layer on the mean token
    attentive  one cross-attention block with a learned query (V-JEPA 1; the LeVJEPA paper's head)
    vjepa2     three self-attention blocks, then the attentive block (V-JEPA 2)
    step       STEP (arXiv 2503.24298): frame position embedding, global token, one bare attention layer
    temporal   ours: narrow transformer with space/time positions and explicit frame differences

With several encoder layers (L > 1) each gets its own input projection and they are summed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.q, self.kv, self.out = heads, nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)

    def forward(self, q, x):
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = self.kv(x).chunk(2, -1)
        z = F.scaled_dot_product_attention(split(self.q(q)), split(k), split(v))
        return self.out(z.transpose(1, 2).flatten(2))


class Block(nn.Module):
    """Pre-norm transformer block; cross-attention when a separate query is given."""

    def __init__(self, dim, heads, drop_path=0.0):
        super().__init__()
        self.n1, self.n2, self.attn, self.p = nn.LayerNorm(dim), nn.LayerNorm(dim), Attention(dim, heads), drop_path
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def skip(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand(len(x), 1, 1, device=x.device) >= self.p
        return x * keep / (1 - self.p)

    def forward(self, x, query=None):
        n = self.n1(x)
        y = x + self.skip(self.attn(n, n)) if query is None else query + self.attn(query, n)
        return y + self.skip(self.mlp(self.n2(y)))


class Linear(nn.Module):
    def __init__(self, shape, classes):
        super().__init__()
        self.norm, self.fc = nn.BatchNorm1d(shape[0] * shape[-1], affine=False), nn.Linear(shape[0] * shape[-1], classes)

    def forward(self, z):
        return self.fc(self.norm(z.mean((2, 3, 4)).flatten(1)))


class Temporal(nn.Module):
    """Covers attentive, vjepa2 and temporal through its options.

    dim         width; None keeps the encoder's 1024 with no input projection
    depth       self-attention blocks before the pooling block
    pos         add learned time and space position embeddings
    diff        add a projection of z_t - z_(t-1), so motion is available from the first layer
    token_drop  fraction of tokens hidden during training
    """

    def __init__(self, shape, classes, dim=None, depth=0, heads=16, pos=False, diff=False,
                 token_drop=0.0, drop_path=0.0, dropout=0.0):
        super().__init__()
        L, T, h, w, D = shape
        self.token_drop, d = token_drop, dim or D
        self.proj = nn.ModuleList(nn.Linear(D, d) for _ in range(L)) if dim or L > 1 else None
        self.diff = nn.ModuleList(nn.Linear(D, d, bias=False) for _ in range(L)) if diff else None
        self.time = nn.Parameter(torch.zeros(1, T, 1, 1, d)) if pos else None
        self.space = nn.Parameter(torch.zeros(1, 1, h, w, d)) if pos else None
        if pos:
            nn.init.trunc_normal_(self.time, std=.02); nn.init.trunc_normal_(self.space, std=.02)
        self.blocks = nn.ModuleList(Block(d, heads, drop_path * (i + 1) / max(depth, 1)) for i in range(depth))
        self.query = nn.Parameter(torch.randn(1, 1, d) * .02)
        self.pool, self.norm = Block(d, heads), nn.LayerNorm(d)
        self.dropout, self.fc = nn.Dropout(dropout), nn.Linear(d, classes)

    def forward(self, z):
        x = z[:, 0] if self.proj is None else sum(p(z[:, i]) for i, p in enumerate(self.proj))
        if self.diff is not None:
            dz = F.pad(z[:, :, 1:] - z[:, :, :-1], (0, 0, 0, 0, 0, 0, 1, 0))
            x = x + sum(p(dz[:, i]) for i, p in enumerate(self.diff))
        if self.time is not None:
            x = x + self.time + self.space
        x = x.flatten(1, 3)
        if self.training and self.token_drop > 0:
            n = x.shape[1]
            keep = torch.rand(x.shape[:2], device=x.device).topk(int(n * (1 - self.token_drop)), dim=1).indices
            x = x.gather(1, keep[..., None].expand(-1, -1, x.shape[-1]))
        for b in self.blocks:
            x = b(x)
        return self.fc(self.dropout(self.norm(self.pool(x, self.query.expand(len(x), -1, -1))[:, 0])))


class Step(nn.Module):
    """STEP: attention without LayerNorm, skip connection or MLP; mean over the global token and frames."""

    def __init__(self, shape, classes, heads=8):
        super().__init__()
        L, T, h, w, D = shape
        self.time = nn.Parameter(torch.randn(1, T, 1, 1, D) * .02)
        self.glob = nn.Parameter(torch.randn(1, 1, D) * .02)
        self.attn, self.fc = Attention(D, heads), nn.Linear(D, classes)

    def forward(self, z):
        x = torch.cat([self.glob.expand(len(z), -1, -1), (z[:, 0] + self.time).flatten(1, 3)], 1)
        return self.fc(self.attn(x, x).mean(1))


HEADS = {
    "linear": lambda s, c, **k: Linear(s, c),
    "attentive": lambda s, c, **k: Temporal(s, c, **k),
    "vjepa2": lambda s, c, **k: Temporal(s, c, **{"depth": 3, **k}),
    "step": lambda s, c, **k: Step(s, c, **k),
    "temporal": lambda s, c, **k: Temporal(s, c, **{"dim": 512, "depth": 4, "heads": 8, "pos": True, "diff": True, **k}),
}


def build(name: str, shape, classes: int, **options) -> nn.Module:
    """shape = (L, T, h, w, D) of one clip's tokens."""
    return HEADS[name](tuple(shape), classes, **options)
