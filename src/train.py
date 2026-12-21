"""Train the classification head of src/classification_head.py on SSv2, encoder frozen.

    python src/train.py                               # default settings
    python src/train.py --max-train-clips 40000 --epochs 3 --max-hours 1.5
    python src/train.py --resume                      # continue from results/weights/last.pt
    python src/train.py --features /Data/aurelien.castillon/features/ssv2_tokens --batch-size 128 --epochs 10

The LeVJEPA paper's probe (src/paper_probe.py) with V-JEPA's SSv2 settings:
    python src/train.py --features /Data/aurelien.castillon/features/ssv2_tokens --head paper --use-cls \
        --batch-size 256 --epochs 20 --lr 1e-3 --warmup-steps 0 --weight-decay 0.01 \
        --final-weight-decay 1e-6 --label-smoothing 0

Every batch goes through the frozen LeVJEPA encoder (about 12 clips/s on an
RTX 4000 Ada), then through the head, which is the only part trained.
A full epoch of SSv2 (168,913 clips) takes about 4 hours; use --max-train-clips
and --max-hours to fit a GPU budget.

With --features, the head trains on tokens cached on disk instead (see
SSv2CachedTokens in src/dataloader_ssv2.py): no encoder, hundreds of clips/s.
Those tokens differ from the raw-video path (whole frame, 7x7 patches, average of
blocks 14/19/24) and cover 113,616 of the 168,913 training clips.

Saves periodically:
    results/weights/last.pt     head + optimiser + progress, used by --resume
    results/weights/best.pt     head with the best validation top-1 so far
    results/training/*.png      loss, accuracy and learning-rate curves
    results/training/history.json
    results/training/final_scores.json   (with --features) best.pt and the last step scored on
                                         the validation clips not used to pick best.pt, and on all
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)      # run as a script: import from the repository root, not from src/

import argparse
import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.classification_head import AttentiveProbeClassificationHead
from src.dataloader_ssv2 import SSv2CachedTokens, SSv2Dataset, SSv2PackedTokens, make_loader
from src.encode_14x14 import unpack4
from src.paper_probe import PaperProbe
from src.models.backbone import LeVJEPABackbone
from src.utils.config import load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video-dir", default="/Data/aurelien.castillon/SSv2/20bn-something-something-v2")
    p.add_argument("--label-dir", default="/Data/aurelien.castillon/SSv2/labels")
    p.add_argument("--model-config", default="configs/model.yaml")
    p.add_argument("--features", default=None,
                   help="folder with cached tokens (full_train/, full_val/); skips the encoder")
    p.add_argument("--packed-status", default=None,
                   help="--features is a 14x14 4-bit cache (src/encode_14x14.py); this is its status.json")
    p.add_argument("--head", choices=["mine", "paper"], default="mine",
                   help="mine = src/classification_head.py, paper = src/paper_probe.py")
    p.add_argument("--mlp-dims", type=int, nargs="+", default=[512],
                   help="--head mine: hidden widths of the MLP (the 174-way output is added)")
    p.add_argument("--no-skip-connection", action="store_true",
                   help="--head mine: no query added to the output of last_probe (the probe over frames)")
    p.add_argument("--use-cls", action="store_true",
                   help="with --features --head paper: the probe also attends to the [cls] token")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--final-weight-decay", type=float, default=None,
                   help="cosine schedule of the weight decay down to this value (default: constant)")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=None, help="default: 0.2 for --head mine, 0 for --head paper")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-train-clips", type=int, default=None, help="random subset of train (default: all)")
    p.add_argument("--max-val-clips", type=int, default=2000, help="fixed random subset of validation")
    p.add_argument("--log-every", type=int, default=50, help="steps between train metrics")
    p.add_argument("--eval-every", type=int, default=2000, help="steps between validations")
    p.add_argument("--checkpoint-every", type=int, default=500, help="steps between saves of last.pt")
    p.add_argument("--max-hours", type=float, default=None, help="save and stop after this much time")
    p.add_argument("--weights-dir", default="results/weights")
    p.add_argument("--plots-dir", default="results/training")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.dropout is None:
        args.dropout = 0.2 if args.head == "mine" else 0.0
    return args


def lr_at(step, total, args):
    """Linear warm-up, then cosine decay to zero."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    t = (step - args.warmup_steps) / max(1, total - args.warmup_steps)
    return args.lr * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def wd_at(step, total, args):
    if args.final_weight_decay is None:
        return args.weight_decay
    t = min(step / max(1, total), 1.0)
    return args.final_weight_decay + (args.weight_decay - args.final_weight_decay) * 0.5 * (1 + math.cos(math.pi * t))


def build_head(args, cfg, num_classes):
    if args.head == "paper":
        return PaperProbe(embed_dim=cfg["embed_dim"], num_heads=16, num_classes=num_classes, dropout=args.dropout)
    return AttentiveProbeClassificationHead(n_frames=cfg["num_frames"], embedding_dim=cfg["embed_dim"],
                                            mlp_dims=[*getattr(args, "mlp_dims", [512]), num_classes], dropout=args.dropout,
                                            skip_connection=not getattr(args, "no_skip_connection", False))


def run_head(head, tokens):
    """tokens is a tensor of patch tokens, or a pair (patch tokens, [cls])."""
    return head(*tokens) if isinstance(tokens, (list, tuple)) else head(tokens)


def encode(backbone, clips):
    """Frozen encoder: (B, T, 3, S, S) -> patch tokens (B, T, H, W, D)."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return backbone(clips.cuda(non_blocking=True)).patches


def open_features(args, split, max_clips=None):
    if args.packed_status:
        return SSv2PackedTokens(args.features, split, args.packed_status, max_clips, with_cls=args.use_cls)
    return SSv2CachedTokens(Path(args.features) / f"full_{split}", max_clips, with_cls=args.use_cls)


def from_cache(tokens):
    """Cached int8 tokens (B, T, H, W, D) -> float tokens on the GPU; [cls] passed through if present."""
    if isinstance(tokens, (list, tuple)):
        patches, cls = tokens
        return from_cache(patches), cls.cuda(non_blocking=True).float()
    if tokens.dtype == torch.uint8:                    # 14x14, 4 bits per value
        return unpack4(tokens.cuda(non_blocking=True))
    return tokens.cuda(non_blocking=True).float() / SSv2CachedTokens.SCALE


@torch.no_grad()
def evaluate(get_tokens, head, loader):
    head.eval()
    loss = top1 = top5 = n = 0
    for clips, labels in loader:
        labels = labels.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = run_head(head, get_tokens(clips)).float()
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        best5 = logits.topk(5, dim=1).indices
        top1 += (best5[:, 0] == labels).sum().item()
        top5 += (best5 == labels[:, None]).any(1).sum().item()
        n += len(labels)
    head.train()
    return {"loss": loss / n, "top1": 100 * top1 / n, "top5": 100 * top5 / n}


def save_plots(history, plots_dir):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    tr, va = history["train"], history["val"]
    step = lambda rows: [r["step"] for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(step(tr), [r["loss"] for r in tr], label="train")
    if va:
        ax.plot(step(va), [r["loss"] for r in va], "o-", label="validation")
    ax.set(xlabel="step", ylabel="cross-entropy", title="Loss")
    ax.grid(alpha=.3); ax.legend()
    fig.savefig(plots_dir / "loss.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(step(tr), [r["top1"] for r in tr], label="train top-1")
    if va:
        ax.plot(step(va), [r["top1"] for r in va], "o-", label="validation top-1")
        ax.plot(step(va), [r["top5"] for r in va], "o--", label="validation top-5")
    ax.set(xlabel="step", ylabel="accuracy (%)", title="Accuracy")
    ax.grid(alpha=.3); ax.legend()
    fig.savefig(plots_dir / "accuracy.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(step(tr), [r["lr"] for r in tr])
    ax.set(xlabel="step", ylabel="learning rate", title="Learning rate")
    ax.grid(alpha=.3)
    fig.savefig(plots_dir / "lr.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    (plots_dir / "history.json").write_text(json.dumps(history, indent=1))


def save_checkpoint(path, head, optimizer, state, args):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")        # write then rename, so a crash never leaves a broken file
    torch.save({"head": head.state_dict(), "optimizer": optimizer.state_dict(),
                "state": state, "args": vars(args)}, tmp)
    tmp.replace(path)


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = load_config(ROOT / args.model_config)

    if args.features:
        train_set = open_features(args, "train", args.max_train_clips)
        val_set = open_features(args, "val", args.max_val_clips)
        get_tokens = from_cache
    else:
        train_set = SSv2Dataset(args.video_dir, args.label_dir, "train", cfg, args.max_train_clips, args.seed)
        val_set = SSv2Dataset(args.video_dir, args.label_dir, "val", cfg, args.max_val_clips, args.seed)
        backbone = LeVJEPABackbone.from_config(cfg).cuda()      # frozen, always in eval mode
        get_tokens = lambda clips: encode(backbone, clips)
    val_loader = make_loader(val_set, args.batch_size, args.num_workers)
    print(f"train {len(train_set)} clips, validation {len(val_set)} clips, {train_set.num_classes} classes")

    assert not args.use_cls or (args.features and args.head == "paper"), "--use-cls needs --features and --head paper"
    head = build_head(args, cfg, train_set.num_classes).cuda()
    print(f"head: {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M trainable parameters")

    # no weight decay on biases, LayerNorms, queries and the positional scale
    decay = [p for p in head.parameters() if p.ndim >= 2]           # V-JEPA: same rule
    no_decay = [p for p in head.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    steps_per_epoch = len(train_set) // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    state = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best_val_top1": -1.0,
             "history": {"train": [], "val": []}}
    weights = ROOT / args.weights_dir
    if args.resume:
        ck = torch.load(weights / "last.pt", map_location="cuda")
        head.load_state_dict(ck["head"]); optimizer.load_state_dict(ck["optimizer"]); state = ck["state"]
        print(f"resumed at step {state['step']} (epoch {state['epoch'] + 1}, batch {state['batch_in_epoch']})")

    start, run = time.time(), {"loss": 0.0, "correct": 0, "seen": 0, "t": time.time()}
    head.train()
    while state["epoch"] < args.epochs:
        # the same shuffled order for an epoch every time, so a resumed run skips exactly what was done
        order = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(args.seed + state["epoch"]))
        order = order[state["batch_in_epoch"] * args.batch_size:].tolist()
        loader = make_loader(train_set, args.batch_size, args.num_workers, indices=order, drop_last=True)

        for clips, labels in loader:
            lr = lr_at(state["step"], total_steps, args)
            for g in optimizer.param_groups:
                g["lr"] = lr
            optimizer.param_groups[0]["weight_decay"] = wd_at(state["step"], total_steps, args)

            labels = labels.cuda(non_blocking=True)
            tokens = get_tokens(clips)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = run_head(head, tokens).float()
            loss = F.cross_entropy(logits, labels, label_smoothing=args.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()

            state["step"] += 1; state["batch_in_epoch"] += 1
            run["loss"] += loss.item() * len(labels)
            run["correct"] += (logits.argmax(1) == labels).sum().item(); run["seen"] += len(labels)

            if state["step"] % args.log_every == 0:
                row = {"step": state["step"], "epoch": state["epoch"] + 1, "lr": lr,
                       "loss": run["loss"] / run["seen"], "top1": 100 * run["correct"] / run["seen"],
                       "clips_per_s": run["seen"] / (time.time() - run["t"])}
                state["history"]["train"].append(row)
                print(f"step {row['step']}/{total_steps}  epoch {row['epoch']}  loss {row['loss']:.3f}  "
                      f"train top-1 {row['top1']:.1f}%  lr {lr:.2e}  {row['clips_per_s']:.1f} clips/s", flush=True)
                run = {"loss": 0.0, "correct": 0, "seen": 0, "t": time.time()}
                save_plots(state["history"], ROOT / args.plots_dir)

            last_step = state["step"] == total_steps
            end_of_epoch = state["batch_in_epoch"] == steps_per_epoch
            if state["step"] % args.eval_every == 0 or last_step or end_of_epoch:
                v = {"step": state["step"], **evaluate(get_tokens, head, val_loader)}
                state["history"]["val"].append(v)
                print(f"validation: loss {v['loss']:.3f}  top-1 {v['top1']:.2f}%  top-5 {v['top5']:.2f}%", flush=True)
                if v["top1"] > state["best_val_top1"]:
                    state["best_val_top1"] = v["top1"]
                    save_checkpoint(weights / "best.pt", head, optimizer, state, args)
                save_plots(state["history"], ROOT / args.plots_dir)

            out_of_time = args.max_hours is not None and time.time() - start > 3600 * args.max_hours
            if state["step"] % args.checkpoint_every == 0 or last_step or out_of_time:
                save_checkpoint(weights / "last.pt", head, optimizer, state, args)
            if out_of_time:
                save_plots(state["history"], ROOT / args.plots_dir)
                print(f"stopped after {args.max_hours} h; continue with --resume")
                return

        state["epoch"] += 1; state["batch_in_epoch"] = 0
        save_checkpoint(weights / "last.pt", head, optimizer, state, args)

    save_plots(state["history"], ROOT / args.plots_dir)
    print(f"done. best validation top-1 {state['best_val_top1']:.2f}% -> {weights / 'best.pt'}")
    if args.features:
        final_scores(args, head, ROOT / args.plots_dir / "final_scores.json", weights / "best.pt")


def final_scores(args, head, out_file, best_file):
    """Score the head as it ends and best.pt on the validation clips never used to pick best.pt
    (index >= max_val_clips) and on the whole validation split (24,777 clips, as in the paper)."""
    full = open_features(args, "val")
    loader = make_loader(full, min(256, args.batch_size), args.num_workers)
    out, sel = {}, args.max_val_clips
    for name, state_dict in (("last", None), ("best", torch.load(best_file, map_location="cuda")["head"])):
        if state_dict is not None:
            head.load_state_dict(state_dict)
        head.eval()
        preds = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for clips, _ in loader:
                preds.append(run_head(head, from_cache(clips)).float().topk(5, 1).indices.cpu())
        p, y = torch.cat(preds), full.labels
        out[name] = {}
        for part, s in (("held_out", slice(sel, None)), ("all", slice(None))):
            hit1 = (p[s, 0] == y[s]).float()
            out[name][part] = {"top1": 100 * hit1.mean().item(),
                               "top5": 100 * (p[s] == y[s, None]).any(1).float().mean().item(),
                               "top1_95ci": 196 * (hit1.std() / len(hit1) ** .5).item(), "clips": len(hit1)}
        print(name, {k: f"top-1 {v['top1']:.2f}%  top-5 {v['top5']:.2f}%" for k, v in out[name].items()}, flush=True)
    Path(out_file).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
