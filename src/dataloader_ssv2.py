"""SSv2 videos with their template label, ready for the frozen LeVJEPA encoder.

    ds = SSv2Dataset(video_dir, label_dir, "train", load_config("configs/model.yaml"))
    clip, label = ds[0]          # clip (16, 3, 224, 224) normalised, label int in [0, 174)

The label is the template with its brackets removed:
"Holding [something] next to [something]" -> "Holding something next to something",
which is a key of labels.json.
"""

from __future__ import annotations

import json
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.video import load_clip

SPLIT_FILES = {"train": "train.json", "val": "validation.json"}


def template_to_label(template: str) -> str:
    return template.replace("[", "").replace("]", "")


def load_label_ids(label_dir: str | Path) -> dict[str, int]:
    """labels.json maps label name -> id as a string; return name -> int."""
    with open(Path(label_dir) / "labels.json") as f:
        return {name: int(i) for name, i in json.load(f).items()}


def class_names(label_dir: str | Path) -> list[str]:
    ids = load_label_ids(label_dir)
    return sorted(ids, key=ids.get)


class SSv2Dataset(Dataset):
    """One item per video of a split: (clip (T, 3, S, S) float, label int).

    max_clips keeps a fixed random subset (same seed, same subset), e.g. for a
    quicker validation.
    """

    def __init__(self, video_dir, label_dir, split: str, model_cfg: dict,
                 max_clips: int | None = None, seed: int = 0):
        ids = load_label_ids(label_dir)
        with open(Path(label_dir) / SPLIT_FILES[split]) as f:
            rows = json.load(f)
        self.items = [(Path(video_dir) / f"{r['id']}.webm", ids[template_to_label(r["template"])]) for r in rows]
        if max_clips is not None and max_clips < len(self.items):
            random.Random(seed).shuffle(self.items)
            self.items = self.items[:max_clips]
        self.cfg = model_cfg
        self.num_classes = len(ids)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        torch.set_num_threads(1)          # one decoding thread per worker
        path, label = self.items[i]
        c = self.cfg
        try:
            clip = load_clip(path, c["num_frames"], c["image_size"], c["mean"], c["std"], c["target_fps"])
        except Exception as e:            # a broken video should not stop a long run
            warnings.warn(f"could not read {path} ({e}); using the next video instead")
            return self[(i + 1) % len(self)]
        return clip, label


def make_loader(dataset: Dataset, batch_size: int, num_workers: int = 8,
                indices: list[int] | None = None, drop_last: bool = False) -> DataLoader:
    """indices: the order in which to read the dataset (None = in order).

    Passing the order explicitly lets training resume in the middle of an epoch.
    """
    return DataLoader(dataset, batch_size=batch_size, sampler=indices, num_workers=num_workers,
                      pin_memory=True, drop_last=drop_last,
                      prefetch_factor=2 if num_workers > 0 else None)


class SSv2CachedTokens(Dataset):
    """Encoder tokens cached on disk, so training skips the encoder entirely.

    Reads a folder written by src/train_old/cache.py (e.g. /Data/.../ssv2_tokens/full_train):
        tokens.npy  int8 (N, 1, 16, 7, 7, 1024): average of blocks 14, 19, 24, each standardised,
                    patches pooled 2x2, stored as round(value * 32)
        labels.npy  int (N,)
        cls.npy     float16 (N, 1024): the encoder's final [cls] token (after its last LayerNorm)
        meta.json   "done" = how many clips were actually encoded
    Videos are in a fixed random order, so the first max_clips are a random subset.
    Items are (int8 tokens (16, 7, 7, 1024), label); divide by SCALE on the GPU.
    With with_cls=True, items are ((int8 tokens, float16 cls (1024,)), label).
    """

    SCALE = 32.0

    def __init__(self, folder: str | Path, max_clips: int | None = None, num_classes: int = 174,
                 with_cls: bool = False):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "meta.json").read_text())
        self.n = meta["done"] if max_clips is None else min(meta["done"], max_clips)
        self.labels = torch.from_numpy(np.load(self.folder / "labels.npy")[: self.n])
        self.num_classes = num_classes
        self.with_cls = with_cls
        self.tokens = self.cls = None     # opened in each worker, see __getitem__

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.tokens is None:
            self.tokens = np.load(self.folder / "tokens.npy", mmap_mode="r")
            self.cls = np.load(self.folder / "cls.npy", mmap_mode="r")
        tokens = torch.from_numpy(np.array(self.tokens[i, 0]))
        if self.with_cls:
            return (tokens, torch.from_numpy(np.array(self.cls[i]))), self.labels[i]
        return tokens, self.labels[i]


class SSv2PackedTokens(Dataset):
    """14x14 tokens stored on 4 bits by src/encode_14x14.py; same use as SSv2CachedTokens.

    Items are (uint8 tokens (16, 14, 14, 512), label), or ((tokens, cls), label) with with_cls=True.
    Two values per byte: decompress on the GPU with src.encode_14x14.unpack4.
    Only the clips listed as done in status.json are used.
    """

    SHARD, SHAPE = 4096, (16, 14, 14, 512)

    def __init__(self, folder: str | Path, split: str, status_file: str | Path, max_clips: int | None = None,
                 num_classes: int = 174, with_cls: bool = False):
        self.folder = Path(folder) / split
        done = json.loads(Path(status_file).read_text())[split]["done"]
        self.n = done if max_clips is None else min(done, max_clips)
        self.labels = torch.from_numpy(np.load(self.folder / "labels.npy")[: self.n])
        self.num_classes, self.with_cls = num_classes, with_cls
        self.files, self.cls = {}, None       # opened in each worker

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        first, size = i // self.SHARD * self.SHARD, int(np.prod(self.SHAPE))
        if first not in self.files:
            self.files[first] = open(self.folder / f"tokens_{first:06d}.bin", "rb", buffering=0)
        data = bytearray(os.pread(self.files[first].fileno(), size, (i - first) * size))
        assert len(data) == size, f"clip {i} is incomplete on disk"
        tokens = torch.frombuffer(data, dtype=torch.uint8).reshape(self.SHAPE)
        if not self.with_cls:
            return tokens, self.labels[i]
        if self.cls is None:
            self.cls = np.load(self.folder / "cls.npy", mmap_mode="r")
        return (tokens, torch.from_numpy(np.array(self.cls[i]))), self.labels[i]
