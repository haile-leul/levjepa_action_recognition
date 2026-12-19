"""Train one head on cached tokens.

    python -m src.train_old.train --name temporal --head temporal --train full_train --dev full_val \
        --opts '{"depth": 4}' --lr 1e-3 --epochs 12

Writes results/train/runs/<name>.json and <cache_dir>/../ssv2_heads/<name>.pt.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.train_old.data import CACHE, CFG, TokenCache
from src.train_old.heads import build
from src.train_old.cache import SCALE
from src.utils.config import set_seed
from src.utils.metrics import count_parameters, log_result

FLIP = torch.arange(CFG["num_classes"])
for a, b in CFG["flip_pairs"]:
    FLIP[a], FLIP[b] = b, a


def flip_tokens(z):
    """Mirror the token grid left-right, which closely matches encoding the mirrored video."""
    return z.flip(4)


@torch.no_grad()
def predict(model, cache, layers, batch_size=256, tta=False):
    model.eval()
    logits = []
    for z, _, _ in cache.batches(batch_size, False, layers=layers):
        z = z.float() / SCALE
        with torch.autocast("cuda", torch.bfloat16):
            p = model(z).float().log_softmax(-1)
            if tta:
                p = torch.logaddexp(p, model(flip_tokens(z)).float().log_softmax(-1)[:, FLIP.cuda()]) - math.log(2)
        logits.append(p.cpu())
    return torch.cat(logits)


def topk(logits, y, k=5):
    hit = logits.topk(k, 1).indices == y[:, None]
    return 100 * hit[:, 0].float().mean().item(), 100 * hit.any(1).float().mean().item()


def train(a):
    set_seed(a.seed)
    # Choices are made on the first clips of the official val split; the final result is reported on the others
    # (src/train_old/evaluate.py). A dev set cut from train would be too easy: SSv2 splits are disjoint in
    # contributors, so train clips share people and rooms with each other.
    tr, va = TokenCache(a.train, 0, a.limit), TokenCache(a.dev, 0, a.dev_clips)
    assert va.meta["split"] == "val" and va.meta["view"] == tr.meta["view"]
    layers = list(range(tr.tokens.shape[1])) if a.layers is None else [tr.meta["layers"].index(l) for l in a.layers]
    shape = (len(layers),) + tr.tokens.shape[2:]
    model = build(a.head, shape, CFG["num_classes"], **a.opts).cuda()
    ema = copy.deepcopy(model).requires_grad_(False)
    decay = [p for p in model.parameters() if p.ndim >= 2 and p.shape[0] != 1]
    other = [p for p in model.parameters() if not (p.ndim >= 2 and p.shape[0] != 1)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(.9, .98), fused=True)
    used = tr.meta["layers"] if tr.meta.get("average") else [tr.meta["layers"][i] for i in layers]
    net = torch.compile(model, dynamic=False) if a.compile else model
    steps, step, hist = a.epochs * (tr.n // a.batch_size), 0, []
    warm, rng, flip = max(1, int(a.warmup * steps)), np.random.default_rng(a.seed), FLIP.cuda()
    yva = torch.from_numpy(va.y)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tot = seen = 0
        for z, _, y in tr.batches(a.batch_size, True, rng, layers, drop_last=True):
            lr = a.lr * (step + 1) / warm if step < warm else a.lr * .5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for g in opt.param_groups:
                g["lr"] = lr
            z = z.float() / SCALE
            if a.flip:
                m = torch.rand(len(z), device=z.device) < .5
                z = torch.where(m[:, None, None, None, None, None], flip_tokens(z), z)
                y = torch.where(m, flip[y], y)
            y2, lam = y, 1.0
            if a.mixup > 0:
                lam = float(np.random.beta(a.mixup, a.mixup)); perm = torch.randperm(len(z), device=z.device)
                z, y2 = lam * z + (1 - lam) * z[perm], y[perm]
            with torch.autocast("cuda", torch.bfloat16):
                out = net(z).float()
            ce = lambda t: F.cross_entropy(out, t, label_smoothing=a.smooth)
            loss = ce(y) if lam == 1.0 else lam * ce(y) + (1 - lam) * ce(y2)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1
            d = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
            if step % 50 == 0:
                tot += loss.item(); seen += 1
        t1, t5 = topk(predict(ema, va, layers), yva)
        hist.append(dict(epoch=ep + 1, loss=tot / max(seen, 1), top1=t1, top5=t5, seconds=time.time() - t0))
        print(f"{a.name} ep {ep + 1}/{a.epochs} loss {hist[-1]['loss']:.3f} dev top1 {t1:.2f} top5 {t5:.2f} ({time.time() - t0:.0f} s)", flush=True)
    res = dict(args={k: v for k, v in vars(a).items()}, params=count_parameters(model), history=hist,
               top1=hist[-1]["top1"], top5=hist[-1]["top5"], seconds=time.time() - t0,
               peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20, train_clips=tr.n, dev_clips=va.n)
    out = Path(CFG["results_dir"]) / "runs"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=1))
    ck = CACHE.parent / "ssv2_heads"; ck.mkdir(exist_ok=True)
    torch.save(dict(state={k: v.cpu() for k, v in ema.state_dict().items()}, head=a.head, opts=a.opts, shape=shape,
                    layers=used, average=bool(tr.meta.get("average")), view=tr.meta["view"],
                    stats=torch.load(CACHE / a.train / "stats.pt", map_location="cpu")), ck / f"{a.name}.pt")
    log_result({"dataset": "ssv2", "feature": f"tokens_7x7 layers={used} view={tr.meta['view']}",
                "head": a.head, "lr": a.lr, "weight_decay": a.wd, "epochs": a.epochs, "batch_size": a.batch_size,
                "seed": a.seed, "top1": res["top1"], "top5": res["top5"], "trainable_params": res["params"],
                "peak_gpu_mem_mb": res["peak_mem_mb"], "train_time_s": res["seconds"], "config": "src/train_old/config.yaml",
                "notes": f"{a.name}; {json.dumps(a.opts)}; {tr.n} train / {va.n} dev clips (first clips of shuffled official val); flip={a.flip} mixup={a.mixup}"})


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True); p.add_argument("--head", required=True)
    p.add_argument("--train", required=True); p.add_argument("--dev", required=True)
    p.add_argument("--dev-clips", type=int, default=5000)
    p.add_argument("--opts", type=json.loads, default={}); p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=.05)
    p.add_argument("--epochs", type=int, default=10); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--warmup", type=float, default=.05); p.add_argument("--smooth", type=float, default=.1)
    p.add_argument("--mixup", type=float, default=0.0); p.add_argument("--ema", type=float, default=.999)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-flip", dest="flip", action="store_false"); p.add_argument("--no-compile", dest="compile", action="store_false")
    return p


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    train(parser().parse_args())
