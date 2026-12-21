"""Video lists, encoder views, and cached-token batches for SSv2."""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.data.video import normalize, read_video, resize_crop, sample_frame_indices, stride_for_fps
from src.utils.config import load_config

CFG = load_config("src/train_old/config.yaml")
MODEL_CFG = load_config("configs/model.yaml")
CACHE = Path(CFG["cache_dir"])


def class_names() -> list[str]:
    d = json.loads((Path(CFG["label_dir"]) / "labels.json").read_text())
    return sorted(d, key=lambda k: int(d[k]))


def videos(split: str) -> list[tuple[str, int]]:
    """Official split ("train" / "val") in a fixed random order, so any prefix is a random subset."""
    ids = {n: i for i, n in enumerate(class_names())}
    fname = {"train": "train.json", "val": "validation.json"}[split]
    rows = json.loads((Path(CFG["label_dir"]) / fname).read_text())
    out = sorted((r["id"], ids[r["template"].replace("[", "").replace("]", "")]) for r in rows)
    order = np.random.default_rng(CFG["seed"]).permutation(len(out))
    return [(f"{CFG['video_dir']}/{out[i][0]}.webm", out[i][1]) for i in order]


class VideoView(Dataset):
    """Decoded, preprocessed clips for the encoder: (T, 3, H, W)."""

    def __init__(self, items, view: dict, hflip: bool = False):
        self.items, self.view, self.hflip = items, view, hflip

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        path, label = self.items[i]
        frames, fps = read_video(path)
        idx = sample_frame_indices(len(frames), MODEL_CFG["num_frames"], stride_for_fps(fps, self.view["fps"]))
        frames, (h, w) = frames[idx], self.view["size"]
        if self.view["resize"] == "crop":
            assert h == w
            x = resize_crop(frames, h)
        else:
            x = F.interpolate(frames.permute(0, 3, 1, 2).float() / 255, size=(h, w), mode="bilinear",
                              align_corners=False, antialias=True).clamp(0, 1)
        if self.hflip:
            x = x.flip(-1)
        return normalize(x, MODEL_CFG["mean"], MODEL_CFG["std"]).half(), label


class TokenCache:
    """Memory-mapped int8 tokens (N, L, T, h, w, D), standardised per layer and channel."""

    def __init__(self, name: str, start: int = 0, stop: int | None = None):
        """Clips start:stop of a cache (negative values count from the end)."""
        self.dir = CACHE / name
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.tokens = np.load(self.dir / "tokens.npy", mmap_mode="r")
        self.cls = np.load(self.dir / "cls.npy", mmap_mode="r")
        self.labels = np.load(self.dir / "labels.npy")
        self.index = np.arange(self.meta["done"])[start:stop]
        self.n = len(self.index)
        self.y = self.labels[self.index]

    def batches(self, batch_size: int, shuffle: bool, rng=None, layers=None, workers: int = 12, drop_last=False):
        """yield (int8 tokens, cls, labels) on the GPU, read by a thread pool."""
        order = rng.permutation(self.index) if shuffle else self.index
        chunks = [order[i:i + batch_size] for i in range(0, self.n, batch_size)]
        if drop_last and len(chunks[-1]) < batch_size:
            chunks.pop()
        layers = list(range(self.tokens.shape[1])) if layers is None else layers
        from concurrent.futures import ThreadPoolExecutor
        shape = (len(layers),) + self.tokens.shape[2:]

        out: queue.Queue = queue.Queue(maxsize=4)
        stop = threading.Event()

        def produce():
            with ThreadPoolExecutor(workers) as ex:
                for c in chunks:
                    if stop.is_set():
                        return
                    buf = torch.empty((len(c),) + shape, dtype=torch.int8, pin_memory=True)
                    view = buf.numpy()

                    def read(j):
                        for k, l in enumerate(layers):
                            view[j, k] = self.tokens[c[j], l]
                    list(ex.map(read, range(len(c))))
                    out.put((buf, torch.from_numpy(np.asarray(self.cls[np.sort(c)])[np.argsort(np.argsort(c))]),
                             torch.from_numpy(self.labels[c])))
            out.put(None)

        threading.Thread(target=produce, daemon=True).start()
        try:
            while (b := out.get()) is not None:
                yield tuple(t.cuda(non_blocking=True) for t in b)
        finally:
            stop.set()
            while not out.empty():
                out.get_nowait()
