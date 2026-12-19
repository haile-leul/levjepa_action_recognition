"""Classify videos with the released head: raw file -> SSv2 template.

    python -m src.train_old.predict clip1.webm clip2.webm
    python -m src.train_old.predict clip.webm --weights weights/levjepa_ssv2_head.pt --top 5
"""

from __future__ import annotations

import argparse

import torch

from src.train_old.cache import SCALE, Encoder, quantise, standardise
from src.train_old.data import CFG, VideoView, class_names
from src.train_old.evaluate import load_head
from src.train_old.train import FLIP, flip_tokens


class Classifier:
    def __init__(self, weights="weights/levjepa_ssv2_head.pt"):
        self.head, ck = load_head(weights)
        self.stats = {k: v.cuda() for k, v in ck["stats"].items()}
        self.view, self.encoder = CFG["views"][ck["view"]], Encoder(ck["layers"])

    @torch.no_grad()
    def __call__(self, paths: list[str]) -> torch.Tensor:
        """Class probabilities (N, 174), averaged over the clip and its mirror image."""
        ds = VideoView([(p, 0) for p in paths], self.view)
        tokens, _ = self.encoder(torch.stack([ds[i][0] for i in range(len(ds))]))
        z = quantise(standardise(tokens, self.stats, average=True)).float() / SCALE   # as in training
        with torch.autocast("cuda", torch.bfloat16):
            a, b = self.head(z).float().softmax(-1), self.head(flip_tokens(z)).float().softmax(-1)
        return (a + b[:, FLIP.cuda()]) / 2


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+"); p.add_argument("--weights", default="weights/levjepa_ssv2_head.pt")
    p.add_argument("--top", type=int, default=3)
    a = p.parse_args()
    names, probs = class_names(), Classifier(a.weights)(a.videos)
    for v, pr in zip(a.videos, probs):
        top = pr.topk(a.top)
        print(v, *(f"  {100 * q:5.1f}%  {names[i]}" for q, i in zip(top.values.tolist(), top.indices.tolist())), sep="\n")
