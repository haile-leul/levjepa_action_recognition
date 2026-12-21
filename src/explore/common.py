"""Shared pieces: config, video lists, frame orderings, cached features."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from src.utils.config import load_config

CFG = load_config("src/explore/config.yaml")
MODEL_CFG = load_config("configs/model.yaml")
FEATURES = Path(CFG["feature_dir"])
FIGURES = Path(CFG["figure_dir"])
T = MODEL_CFG["num_frames"]


def class_names() -> list[str]:
    with open(Path(CFG["label_dir"]) / "labels.json") as f:
        d = json.load(f)
    names = [""] * len(d)
    for name, i in d.items():
        names[int(i)] = name
    return names


def focus_classes() -> set[int]:
    return {c for p in CFG["mirror_pairs"] + CFG["control_pairs"] for c in p[:2]}


def ssv2_videos(split: str) -> list[tuple[str, int]]:
    """Class-balanced random subset of an official split: [(path, class id)].

    split is "train" or "val". Probes are fitted on train and tested on val.
    """
    ids = {name: i for i, name in enumerate(class_names())}
    fname = {"train": "train.json", "val": "validation.json"}[split]
    with open(Path(CFG["label_dir"]) / fname) as f:
        rows = json.load(f)
    by_class: dict[int, list[str]] = {}
    for r in rows:
        c = ids[r["template"].replace("[", "").replace("]", "")]
        by_class.setdefault(c, []).append(r["id"])
    rng, focus, out = random.Random(CFG["seed"]), focus_classes(), []
    for c in sorted(by_class):
        n = CFG[f"{split}_focus" if c in focus else f"{split}_other"]
        vids = sorted(by_class[c])
        out += [(f"{CFG['video_dir']}/{v}.webm", c) for v in rng.sample(vids, min(n, len(vids)))]
    return out


def ucf_videos() -> list[tuple[str, int]]:
    rng, out = random.Random(CFG["seed"]), []
    for c, d in enumerate(sorted(p for p in Path(CFG["ucf_dir"]).iterdir() if p.is_dir())):
        vids = sorted(str(v) for v in d.glob("*.avi"))
        out += [(v, c) for v in rng.sample(vids, min(CFG["ucf_per_class"], len(vids)))]
    return out


# --- frame orderings: each returns the 16 positions to read from the clip ---

def block_reverse(w: int) -> np.ndarray:
    """Blocks of w frames in reverse order, each block still played forwards."""
    return np.arange(T).reshape(-1, w)[::-1].reshape(-1)


def local_reverse(w: int) -> np.ndarray:
    """Blocks of w frames in the right order, each block played backwards."""
    return np.arange(T).reshape(-1, w)[:, ::-1].reshape(-1)


def load(name: str) -> dict:
    """Load a cache written by extract.py: {"labels", "<variant>/<feature>", ...}."""
    z = np.load(FEATURES / f"{name}.npz")
    return {k: z[k] for k in z.files}
