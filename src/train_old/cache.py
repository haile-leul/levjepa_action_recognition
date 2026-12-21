"""Run the frozen encoder once and store its patch tokens.

    python -m src.train_old.cache --name full --split train --view squash224 --layers 14 19 24 --average
    python -m src.train_old.cache --name pilot --split train --view crop224 --layers 16 20 24 --limit 8000

Tokens are averaged over 2x2 patches (14x14 -> 7x7 per frame), standardised per
channel and stored as int8: 0.8 MB per clip and layer instead of 6.4 MB.
An interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.models.backbone import LeVJEPABackbone
from src.train_old.fast_attention import speed_up
from src.train_old.data import CACHE, CFG, MODEL_CFG, VideoView, videos

SCALE = 32.0    # int8 = standardised value * 32, so the range is about +-4 standard deviations


class Encoder:
    """Frozen encoder returning pooled tokens of chosen blocks: (B, L, T, h, w, D) and CLS (B, D)."""

    def __init__(self, layers: list[int]):
        self.backbone = LeVJEPABackbone.from_config(MODEL_CFG).to("cuda")
        self.enc, self.layers, self.kept = speed_up(self.backbone.model.encoder), layers, {}
        for i, block in enumerate(self.enc.blocks, start=1):
            block.forward = torch.compile(block.forward)
            if i in layers:
                block.register_forward_hook(lambda _m, _i, o, i=i: self.kept.__setitem__(i, o))

    @torch.no_grad()
    def __call__(self, x: torch.Tensor):
        b, t, _, h, w = x.shape
        with torch.autocast("cuda", torch.bfloat16):
            final = self.enc(x.cuda(non_blocking=True).float().permute(0, 2, 1, 3, 4))
        out = []
        for l in self.layers:
            # the last block is read after the final LayerNorm, like last_hidden_state
            z = (final if l == len(self.enc.blocks) else self.kept[l])[:, 1:].float()
            z = z.reshape(b * t, h // 16, w // 16, -1).permute(0, 3, 1, 2)
            out.append(F.avg_pool2d(z, 2).permute(0, 2, 3, 1).reshape(b, t, h // 32, w // 32, -1))
        return torch.stack(out, 1), final[:, 0].float()


def standardise(z, st, average):
    """Standardise each layer; optionally average the layers into one (B, 1, T, h, w, D)."""
    z = (z - st["mean"]) / st["std"]
    return z.mean(1, keepdim=True) / st["average_std"] if average else z


def make_stats(z):
    st = {"mean": z.mean((0, 2, 3, 4))[None, :, None, None, None], "std": z.std((0, 2, 3, 4))[None, :, None, None, None]}
    st["average_std"] = ((z - st["mean"]) / st["std"]).mean(1).std((0, 1, 2, 3))
    return st


def quantise(z):
    return (z * SCALE).round().clamp(-127, 127).to(torch.int8)


def build(name, split, view, layers, limit=None, hflip=False, stats_from=None, batch_size=16, average=False):
    items = videos(split)[:limit]
    d, v = CACHE / name, CFG["views"][view]
    d.mkdir(parents=True, exist_ok=True)
    h, w = v["size"]
    shape = (len(items), 1 if average else len(layers), MODEL_CFG["num_frames"], h // 32, w // 32, MODEL_CFG["embed_dim"])
    meta_file = d / "meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        assert meta["shape"] == list(shape) and meta["view"] == view, "cache exists with other settings"
        tok, cls = (np.lib.format.open_memmap(d / f"{k}.npy", mode="r+") for k in ("tokens", "cls"))
    else:
        meta = dict(name=name, split=split, view=view, layers=layers, shape=list(shape), average=average, hflip=hflip, done=0, seconds=0.0)
        tok = np.lib.format.open_memmap(d / "tokens.npy", "w+", np.int8, shape)
        cls = np.lib.format.open_memmap(d / "cls.npy", "w+", np.float16, (len(items), shape[-1]))
        np.save(d / "labels.npy", np.array([y for _, y in items]))
    start = meta["done"]
    if start >= len(items):
        return print(f"{name}: complete")
    loader = DataLoader(Subset(VideoView(items, v, hflip), range(start, len(items))), batch_size=batch_size,
                        num_workers=12, pin_memory=True, prefetch_factor=2)
    encoder = Encoder(layers)
    stats = d / "stats.pt"
    if stats_from and not stats.exists():
        torch.save(torch.load(CACHE / stats_from / "stats.pt"), stats)
    st = torch.load(stats, map_location="cuda") if stats.exists() else None

    pending, t0, before, i = [], time.time(), meta["seconds"], start

    def write(z, c):
        nonlocal i
        tok[i:i + len(z)] = quantise(standardise(z, st, average)).cpu().numpy()
        cls[i:i + len(z)] = c.cpu().numpy()
        i += len(z)

    for step, (x, _) in enumerate(loader):
        z, c = encoder(x)
        if st is None:                 # statistics from the first 16 batches
            pending.append((z, c))
            if len(pending) < 16 and (step + 1) * batch_size < len(items):
                continue
            st = make_stats(torch.cat([p[0] for p in pending]))
            torch.save(st, stats)
            for p in pending:
                write(*p)
            pending = []
        else:
            write(z, c)
        if step % 100 == 0 or i == len(items):
            meta.update(done=i, seconds=before + time.time() - t0)
            meta_file.write_text(json.dumps(meta))
            print(f"{name}: {i}/{len(items)}  {(i - start) / (time.time() - t0):.1f} clips/s", flush=True)
    tok.flush(); cls.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--view", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[24])
    p.add_argument("--limit", type=int)
    p.add_argument("--hflip", action="store_true")
    p.add_argument("--stats-from")
    p.add_argument("--average", action="store_true", help="store the mean of the standardised layers")
    a = p.parse_args()
    build(a.name, a.split, a.view, a.layers, a.limit, a.hflip, a.stats_from, average=a.average)
