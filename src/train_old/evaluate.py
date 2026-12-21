"""Final scores of trained heads on the official SSv2 validation split, plus figures.

    python -m src.train_old.evaluate final            # name(s) of heads trained with train.py

The first 5,000 (shuffled) val clips were used to choose between heads, so the
headline number is computed on the other 19,777 ("test"). "all" is the full split,
comparable with published results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.train_old.data import CACHE, CFG, TokenCache, class_names
from src.train_old.heads import build
from src.train_old.train import predict, topk

DEV = 5000


def load_head(path):
    ck = torch.load(path, map_location="cpu")
    model = build(ck["head"], ck["shape"], CFG["num_classes"], **ck["opts"])
    model.load_state_dict(ck["state"])
    return model.cuda().eval(), ck


def scores(logits, y):
    out = {}
    for name, s in (("dev", slice(0, DEV)), ("test", slice(DEV, None)), ("all", slice(None))):
        hit = (logits[s].argmax(1) == y[s]).double()
        t1, t5 = topk(logits[s], y[s])
        out[name] = dict(top1=t1, top5=t5, top1_ci=196 * (hit.std() / len(hit) ** .5).item(), n=len(hit))
    return out


def per_class(logits, y):
    pred, y = logits.argmax(1).numpy(), y.numpy()
    conf = np.zeros((174, 174), int)
    np.add.at(conf, (y, pred), 1)
    return conf


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", help="several names are averaged into an ensemble")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    va = TokenCache("full_val"); y = torch.from_numpy(va.y); res = {}
    total = {"plain": 0, "flip_tta": 0}
    for n in a.names:
        model, ck = load_head(CACHE.parent / "ssv2_heads" / f"{n}.pt")
        for mode, tta in (("plain", False), ("flip_tta", True)):
            l = predict(model, va, [0], tta=tta)
            res[f"{n}/{mode}"] = scores(l, y); total[mode] = total[mode] + l.exp()
    if len(a.names) > 1:
        for mode in total:
            res[f"ensemble/{mode}"] = scores(total[mode], y)
    names = class_names(); conf = per_class(total["flip_tta"][DEV:], y[DEV:])
    acc = conf.diagonal() / conf.sum(1).clip(1)
    off = conf / conf.sum(1, keepdims=True).clip(1); np.fill_diagonal(off, 0)
    res["per_class_top1"] = {names[i]: float(acc[i]) for i in np.argsort(-acc)}
    res["top_confusions"] = [dict(true=names[i // 174], predicted=names[i % 174], rate=float(off.flat[i])) for i in np.argsort(-off, None)[:25]]
    res["mean_class_top1"] = float(acc.mean())
    out = Path(CFG["results_dir"]) / f"eval_{a.out or a.names[0]}.json"
    out.write_text(json.dumps(res, indent=1)); np.save(CACHE.parent / f"confusion_{a.out or a.names[0]}.npy", conf)
    for k, v in res.items():
        if "/" in k: print(k, {s: f"{r['top1']:.2f}±{r['top1_ci']:.2f} / {r['top5']:.2f}" for s, r in v.items()})
