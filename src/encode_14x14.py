"""Encode SSv2 with frozen LeVJEPA and store every patch token (14x14) on 4 bits per value.

    python -m src.encode_14x14                           # validation, then train; resumes where it stopped
    python -m src.encode_14x14 --splits train --start 98304 --out /other/disk/ssv2_14x14 \
        --status-dir encoding_14x14_machine2             # the rest, on another machine

Same features as the old 7x7 cache, without the 2x2 pooling: whole frame squashed to 224x224,
16 frames spread over the video, average of blocks 14, 19 and 24, each standardised per channel.

Files in --out/<split>/ :
    tokens_000000.bin, tokens_004096.bin, ...   SHARD clips each, named after their first clip.
        One clip = 16*14*14*512 bytes = 1.6 MB: uint8, two values per byte (low 4 bits first).
        value = (code - 7.5) * STEP, see unpack4().
    cls.npy (float16, N x 1024) and labels.npy

Progress is written to --status-dir (in the repository):
    status.json                    how many clips are done in each split, and why it stopped
    encoded_<split>.txt, remaining_<split>.txt      SSv2 video ids, in encoding order
    stats.json                     mean / std used for standardising. Another machine MUST reuse it.

Stops cleanly (exit code 3) when the disk has less than --min-free-gb free.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.models.backbone import LeVJEPABackbone
from src.train_old.data import CFG, MODEL_CFG, VideoView, videos
from src.train_old.fast_attention import speed_up

LAYERS = (14, 19, 24)
VIEW = "squash224"
SHARD = 4096
STEP = 0.335                    # near-optimal step of a 16-level quantiser for a unit Gaussian
GRID = (16, 14, 14, 1024)
CLIP_BYTES = 16 * 14 * 14 * 512
DISK_FULL = 3                   # exit code


def pack4(z: torch.Tensor) -> torch.Tensor:
    """Standardised values (..., D) -> uint8 (..., D/2)."""
    q = ((z / STEP).floor() + 8).clamp(0, 15).to(torch.uint8)
    return q[..., ::2] | (q[..., 1::2] << 4)


def unpack4(b: torch.Tensor) -> torch.Tensor:
    """uint8 (..., D/2) -> float values (..., D)."""
    return torch.stack([b & 15, b >> 4], -1).flatten(-2).float().sub_(7.5).mul_(STEP)      # in place: saves GPU memory


class Encoder:
    """Frozen encoder: clips (B, T, 3, H, W) -> tokens of LAYERS (B, 3, T*14*14, D) and CLS (B, D)."""

    def __init__(self):
        backbone = LeVJEPABackbone.from_config(MODEL_CFG).to("cuda")
        self.enc, self.kept = speed_up(backbone.model.encoder), {}
        for i, block in enumerate(self.enc.blocks, start=1):
            block.forward = torch.compile(block.forward)
            if i in LAYERS:
                block.register_forward_hook(lambda _m, _i, o, i=i: self.kept.__setitem__(i, o))

    @torch.no_grad()
    def __call__(self, x):
        with torch.autocast("cuda", torch.bfloat16):
            final = self.enc(x.cuda(non_blocking=True).float().permute(0, 2, 1, 3, 4))
        # the last block is read after the final LayerNorm
        z = [(final if l == len(self.enc.blocks) else self.kept[l])[:, 1:].float() for l in LAYERS]
        return torch.stack(z, 1), final[:, 0].float()


def loader(items, start, stop, batch_size, workers):
    return DataLoader(Subset(VideoView(items, CFG["views"][VIEW]), range(start, stop)), batch_size=batch_size,
                      num_workers=workers, pin_memory=True, prefetch_factor=2)


def compute_stats(encoder, batch_size, workers, n=256):
    """Per layer and channel mean / std, and std of the average of the standardised layers (first n train clips)."""
    count, s1, s2 = 0, 0.0, 0.0
    for x, _ in loader(videos("train"), 0, n, batch_size, workers):
        z = encoder(x)[0].transpose(1, 2).flatten(0, 1).double()     # (tokens, 3, D)
        count += len(z); s1 = s1 + z.sum(0); s2 = s2 + torch.einsum("nld,nmd->lmd", z, z)
    mean = s1 / count
    cov = s2 / count - mean[:, None] * mean[None]
    std = torch.diagonal(cov).T.sqrt()                               # (3, D)
    average_std = (cov / (std[:, None] * std[None])).mean((0, 1)).sqrt()
    return {k: v.cpu().tolist() for k, v in dict(mean=mean, std=std, average_std=average_std).items()}


def write_atomic(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def encode(split, encoder, st, args):
    items = videos(split)
    n, d = len(items), Path(args.out) / split
    d.mkdir(parents=True, exist_ok=True)
    ids = [Path(p).stem for p, _ in items]
    sdir, status_file = Path(args.status_dir), Path(args.status_dir) / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    first = args.start if split == "train" else 0
    s = status.setdefault(split, {"first": first, "done": first, "total": n})
    assert s["first"] == first and s["total"] == n, "status.json belongs to another run"

    def report(state):
        s.update(done=i, state=state, machine=socket.gethostname(), folder=str(d), time=time.strftime("%F %T"),
                 free_gb=round(shutil.disk_usage(d).free / 2**30, 1))
        write_atomic(sdir / f"encoded_{split}.txt", "".join(v + "\n" for v in ids[first:i]))
        write_atomic(sdir / f"remaining_{split}.txt", "".join(v + "\n" for v in ids[i:]))
        write_atomic(status_file, json.dumps(status, indent=1))
        print(f"{split}: {i}/{n}  {state}  {(i - start) / (time.time() - t0):.1f} clips/s  "
              f"{s['free_gb']} GB free", flush=True)

    i = start = s["done"]
    t0 = time.time()
    if i >= n:
        return
    if not (d / "cls.npy").exists():
        np.lib.format.open_memmap(d / "cls.npy", "w+", np.float16, (n, 1024))
        np.save(d / "labels.npy", np.array([y for _, y in items]))
    cls, out, shard = np.load(d / "cls.npy", mmap_mode="r+"), None, None

    def sync():
        if out is not None:
            os.fsync(out.fileno())
        cls.flush()

    for step, (x, _) in enumerate(loader(items, start, n if args.limit is None else min(n, start + args.limit),
                                         args.batch_size, args.workers)):
        if shutil.disk_usage(d).free < args.min_free_gb * 2**30:
            sync(); report("stopped: disk almost full")
            sys.exit(DISK_FULL)
        z, c = encoder(x)
        z = ((z - st["mean"]) / st["std"]).mean(1) / st["average_std"]
        packed = pack4(z).cpu().numpy()
        for b in packed:
            if out is None or i // SHARD != shard:
                sync()
                if out is not None:
                    out.close()
                shard = i // SHARD
                f = d / f"tokens_{shard * SHARD:06d}.bin"
                f.touch()
                out = open(f, "r+b", buffering=0)
            out.seek((i % SHARD) * CLIP_BYTES)
            data = b.tobytes()
            assert out.write(data) == CLIP_BYTES, "short write: disk full?"
            cls[i] = c[i - start - step * args.batch_size].cpu().numpy()
            i += 1
        if step % 50 == 49:
            sync(); report("running")
    sync(); report("complete" if i == n else "limit reached")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="/Data/aurelien.castillon/features/ssv2_14x14")
    p.add_argument("--status-dir", default="encoding_14x14")
    p.add_argument("--stats", default="encoding_14x14/stats.json")
    p.add_argument("--splits", nargs="+", default=["val", "train"])
    p.add_argument("--start", type=int, default=0, help="first train clip to encode (multiple of SHARD)")
    p.add_argument("--limit", type=int, help="clips per split, for tests")
    p.add_argument("--min-free-gb", type=float, default=5.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    assert args.start % SHARD == 0, f"--start must be a multiple of {SHARD}"
    Path(args.status_dir).mkdir(parents=True, exist_ok=True)
    encoder, stats = Encoder(), Path(args.stats)
    if not stats.exists():
        assert args.start == 0, "copy stats.json from the first machine"
        write_atomic(stats, json.dumps(compute_stats(encoder, args.batch_size, args.workers)))
    st = {k: torch.tensor(v, dtype=torch.float32, device="cuda") for k, v in json.loads(stats.read_text()).items()}
    st = {"mean": st["mean"][None, :, None], "std": st["std"][None, :, None], "average_std": st["average_std"]}
    for split in args.splits:
        encode(split, encoder, st, args)


if __name__ == "__main__":
    main()
