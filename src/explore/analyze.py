"""All analyses on the cached features. Writes figures + metrics.json.

    python -m src.explore.analyze            # everything
    python -m src.explore.analyze pairs      # one experiment

Convention: probes are fitted on clips from the SSv2 train split and evaluated
on the validation split. "Centred" cosine = cosine after subtracting the mean
feature of the forward train clips.
"""

from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.explore import common as C
from src.explore.probe import Probe

BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b0b0b0",
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "xtick.color": "#555", "ytick.color": "#333", "text.color": INK,
})
MIRROR, CONTROL = C.CFG["mirror_pairs"], C.CFG["control_pairs"]
NAMES = C.class_names()
METRICS: dict = {}
_cache: dict = {}


def data(name):
    if name not in _cache:
        _cache[name] = C.load(name)
    return _cache[name]


def feat(d, variant, kind="cls"):
    if kind == "cls":
        return d[f"{variant}/cls"].astype(np.float32)
    if kind == "mean":
        return d[f"{variant}/frames"].astype(np.float32).mean(1)
    if kind == "cls+mean":
        return np.concatenate([feat(d, variant), feat(d, variant, "mean")], 1)
    raise ValueError(kind)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def cos(a, b):
    return (unit(a) * unit(b)).sum(-1)


def ci(x, n=2000, seed=0):
    """Mean and 95% bootstrap interval."""
    x = np.asarray(x, float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


def dots(ax, y, stats, color, label=None, **kw):
    s = np.array(stats)
    ax.hlines(y, s[:, 1], s[:, 2], color=color, lw=2, alpha=.45)
    ax.plot(s[:, 0], y, "o", color=color, ms=6.5, mec="white", mew=.8, label=label, ls="none", **kw)


def save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.png")
    plt.close(fig)
    print("saved", name, flush=True)


# ---------------------------------------------------------------- 1. invariance
def invariance():
    """How far does each manipulation move the embedding of the same video?"""
    tr, va = data("train"), data("val")
    labels, rng = va["labels"], np.random.default_rng(0)
    ok = va["shifted"] >= 3
    rows = [("hflip", "Mirrored left-right"), ("shift", "Window shifted by ≤0.5 s"), ("rev", "Reversed"),
            ("shuffle", "Frames shuffled"), ("static", "One frame repeated")]
    other_same = np.array([rng.choice(np.flatnonzero((labels == c) & (np.arange(len(labels)) != i)))
                           for i, c in enumerate(labels)])
    other_diff = np.array([rng.choice(np.flatnonzero(labels != c)) for c in labels])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    res = {}
    for ax, kind, title in zip(axes, ("cls", "mean"), ("CLS token", "Mean of patch tokens")):
        mu, f = feat(tr, "fwd", kind).mean(0), feat(va, "fwd", kind)
        stats, raw = {}, {}
        for v, name in rows:
            g, m = feat(va, v, kind), ok if v == "shift" else np.ones(len(f), bool)
            stats[name], raw[name] = ci(cos(f - mu, g - mu)[m]), float(cos(f, g)[m].mean())
        for name, idx in (("Other video, same class", other_same), ("Other video, other class", other_diff)):
            stats[name], raw[name] = ci(cos(f - mu, f[idx] - mu)), float(cos(f, f[idx]).mean())
        y = np.arange(len(stats))[::-1]
        dots(ax, y, list(stats.values()), BLUE)
        for yy, (n, s) in zip(y, stats.items()):
            ax.annotate(f"{s[0]:.2f}", (s[0], yy), (0, 8), textcoords="offset points", ha="center", fontsize=8.5)
        ax.set(yticks=y, yticklabels=list(stats), xlim=(-.1, 1.08), ylim=(-.5, len(y) - .3),
               xlabel="Centred cosine similarity to the original clip", title=title)
        res[kind] = {"centred": stats, "raw_cosine": raw}
    fig.suptitle("How much does each change move the embedding of a clip?", x=.02, ha="left", y=1.03)
    save(fig, "01_invariance")
    METRICS["invariance"] = res


# ---------------------------------------------------------- 2. original experiment
def original():
    """sim(A, B reversed) - sim(A, B), for every pair, as in src/test_reverse.py."""
    tr, va = data("train"), data("val")
    mu, lab = feat(tr, "fwd").mean(0), va["labels"]
    F, R = unit(feat(va, "fwd") - mu), unit(feat(va, "rev") - mu)
    rawF, rawR = unit(feat(va, "fwd")), unit(feat(va, "rev"))

    # the opening / closing heatmap, raw and centred
    a, b = np.flatnonzero(lab == 46)[:32], np.flatnonzero(lab == 5)[:32]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for ax, f, r, t in ((axes[0], rawF, rawR, "Raw cosine"), (axes[1], F, R, "Centred cosine")):
        s = np.concatenate([f[a] @ f[b].T, f[a] @ r[b].T], 1)
        im = ax.imshow(s, cmap="Blues", aspect="auto")
        ax.axvline(31.5, color=ORANGE, lw=2)
        ax.grid(False)
        ax.set(title=f"{t}: forward {s[:, :32].mean():.3f}, reversed {s[:, 32:].mean():.3f}",
               xlabel="Closing  |  Closing reversed", ylabel="Opening")
        fig.colorbar(im, ax=ax)
    save(fig, "02a_opening_closing_heatmap")

    rng, res = np.random.default_rng(0), {}
    for a, b, name in MIRROR + CONTROL:
        ia, ib = np.flatnonzero(lab == a), np.flatnonzero(lab == b)
        # both directions: A vs reversed B, and B vs reversed A; D[i, j] = change of similarity
        Ds = [F[ia] @ (R[ib] - F[ib]).T, F[ib] @ (R[ia] - F[ia]).T]
        boots = []
        for _ in range(2000):
            boots.append(np.mean([D[np.ix_(rng.integers(0, D.shape[0], D.shape[0]),
                                           rng.integers(0, D.shape[1], D.shape[1]))].mean() for D in Ds]))
        own = []   # same class: does reversing push a video away from its own class?
        for i in (ia, ib):
            D = F[i] @ (R[i] - F[i]).T
            own.append(D[~np.eye(len(i), dtype=bool)].mean())
        res[name] = {"delta_mirror": [float(np.mean([D.mean() for D in Ds])), *map(float, np.percentile(boots, [2.5, 97.5]))],
                     "delta_own": float(np.mean(own)),
                     "sim_forward": float((F[ia] @ F[ib].T).mean()), "sim_reversed": float((F[ia] @ R[ib].T).mean()),
                     "raw_forward": float((rawF[ia] @ rawF[ib].T).mean()), "raw_reversed": float((rawF[ia] @ rawR[ib].T).mean())}
    order = sorted((p[2] for p in MIRROR), key=lambda n: res[n]["delta_mirror"][0]) 
    ctrl = sorted((p[2] for p in CONTROL), key=lambda n: res[n]["delta_mirror"][0])
    names = ctrl + order
    y = np.r_[np.arange(len(ctrl)), np.arange(len(order)) + len(ctrl) + 1]
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.axvline(0, color="#888", lw=1)
    dots(ax, y, [res[n]["delta_mirror"] for n in names], BLUE, "to the partner class")
    ax.plot([res[n]["delta_own"] for n in names], y, "D", color=ORANGE, ms=5.5, mec="white", mew=.8, label="to its own class")
    ax.set(yticks=y, yticklabels=names, xlabel="Change in centred cosine when the clip is reversed",
           title="Does reversing a clip bring it closer to the partner class?")
    ax.text(1.01, y[0] + 2, "control\npairs", transform=ax.get_yaxis_transform(), color="#555")
    ax.text(1.01, y[len(ctrl)] + 7, "time-mirror\npairs", transform=ax.get_yaxis_transform(), color="#555")
    ax.legend(loc="lower right")
    save(fig, "02b_all_pairs_similarity_change")
    METRICS["original"] = res


# ----------------------------------------------------------- 3 + 4. pair analyses
def pairs():
    tr, va = data("train"), data("val")
    ltr, lva, res = tr["labels"], va["labels"], {}
    variants = ["fwd", "rev", "shuffle", "static", "hflip", "revhflip"]
    for a, b, name in MIRROR + CONTROL:
        r = {}
        for kind in ("cls", "mean"):
            X, V = feat(tr, "fwd", kind), {v: feat(va, v, kind) for v in variants}
            sel, te = np.isin(ltr, (a, b)), np.isin(lva, (a, b))
            p = Probe(X[sel], (ltr[sel] == a).astype(int))
            y = (lva[te] == a).astype(int)
            r[kind] = {v: ci((p.margin(V[v][te]) > 0) == y) for v in variants}
            # fraction of the way from a class to its partner covered by reversing.
            # measured on the probe's score: the probe comes from train, all distances from val
            sgn = np.where(y == 1, -1, 1)
            move = (p.margin(V["rev"][te]) - p.margin(V["fwd"][te])) * sgn
            proj, rng, boots = p.margin(V["fwd"][te]), np.random.default_rng(0), []
            pa, pb, ma, mb = proj[y == 1], proj[y == 0], move[y == 1], move[y == 0]
            frac = lambda pa, pb, ma, mb: .5 * (ma.mean() + mb.mean()) / (pa.mean() - pb.mean())
            for _ in range(2000):
                i, j = rng.integers(0, len(pa), len(pa)), rng.integers(0, len(pb), len(pb))
                boots.append(frac(pa[i], pb[j], ma[i], mb[j]))
            r[kind]["fraction"] = [float(frac(pa, pb, ma, mb)), *map(float, np.percentile(boots, [2.5, 97.5]))]
        res[name] = r
    METRICS["pairs"] = res
    names = [p[2] for p in CONTROL][::-1] + sorted((p[2] for p in MIRROR), key=lambda n: -res[n]["cls"]["rev"][0])
    nc = len(CONTROL)
    y = np.r_[np.arange(nc), np.arange(len(MIRROR)) + nc + 1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 7.5), sharey=True)
    for ax, kind, t in zip(axes, ("cls", "mean"), ("CLS token", "Mean of patch tokens")):
        ax.axvline(50, color="#888", lw=1, ls="--")
        f, r = (100 * np.array([res[n][kind][v] for n in names]) for v in ("fwd", "rev"))
        ax.hlines(y, r[:, 0], f[:, 0], color="#d5d5d5", lw=1.5)
        dots(ax, y, f, BLUE, "played forwards")
        dots(ax, y, r, ORANGE, "played backwards")
        ax.set(yticks=y, yticklabels=names, xlim=(-3, 103), xlabel="Accuracy against the original label (%)", title=t)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.08), ncol=2)
    fig.suptitle("A-vs-B probes trained on forward clips. Below 50% = the reversed clip is read as the opposite action",
                 x=.02, ha="left", y=.95)
    save(fig, "03_pair_probes_forward_vs_reversed")

    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.axvline(0, color="#888", lw=1); ax.axvline(1, color="#888", lw=1, ls="--")
    for kind, c, l, o in (("cls", BLUE, "CLS", .13), ("mean", AQUA, "Mean patches", -.13)):
        # only defined when the forward clips of the two classes can be told apart
        ok = np.array([res[n][kind]["fwd"][1] > .55 for n in names])
        dots(ax, (y + o)[ok], [res[n][kind]["fraction"] for n, k in zip(names, ok) if k], c, l)
    ax.set(yticks=y, yticklabels=names, xlim=(-1, 3), ylim=(-.7, y[-1] + .7),
           xlabel="Fraction of the distance to the partner class covered by reversing (0 = time direction ignored,\n"
           "1 = lands on the partner class). No dot: the probe cannot separate the pair even forwards.", title="How far does reversal move a clip towards its time-mirror class?")
    ax.legend(loc="lower right")
    save(fig, "04_fraction_of_way_to_mirror_class")

    # directions on screen: reversal and mirroring should cancel out
    sel = ["Pushing left-right / right-left", "Pulling left-right / right-left", "Camera turning left / right",
           "Moving up / down", "Camera turning up / down"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), sharey=True)
    cols = [("fwd", BLUE, "original"), ("rev", ORANGE, "reversed"), ("hflip", AQUA, "mirrored left-right"),
            ("revhflip", "#6a4ce2", "reversed + mirrored")]
    for ax, kind, title in zip(axes, ("cls", "mean"), ("CLS token", "Mean of patch tokens")):
        for k, (v, c, l) in enumerate(cols):
            s = 100 * np.array([res[n][kind][v] for n in sel])
            x = np.arange(len(sel)) + (k - 1.5) * .2
            ax.bar(x, s[:, 0], .18, color=c, label=l)
            ax.errorbar(x, s[:, 0], [s[:, 0] - s[:, 1], s[:, 2] - s[:, 0]], fmt="none", ecolor="#555", lw=1)
        ax.axhline(50, color="#888", lw=1, ls="--")
        ax.set(xticks=range(len(sel)), ylim=(0, 105), title=title)
        ax.set_xticklabels([n.replace(" / ", " /\n").replace(" ", "\n", 1) for n in sel], fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Accuracy vs original label (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.1))
    save(fig, "05_reverse_and_mirror")


# ------------------------------------------------------------- 5. arrow of time
def fit_arrow(d, kind="cls", f="fwd", r="rev", mask=None):
    m = np.ones(len(d["labels"]), bool) if mask is None else mask
    x0, x1 = feat(d, f, kind)[m], feat(d, r, kind)[m]
    g = np.arange(len(x0))
    return Probe(np.r_[x0, x1], np.r_[np.zeros(len(x0)), np.ones(len(x1))], np.r_[g, g])


def arrow_scores(p, x0, x1):
    """Per video: single-clip accuracy, and choosing the reversed one out of the two."""
    m0, m1 = p.margin(x0), p.margin(x1)
    return ((m0 < 0).astype(float) + (m1 > 0)) / 2, (m1 > m0).astype(float)


def arrow():
    tr, va, ucf = data("train"), data("val"), data("ucf")
    res = {}
    for kind in ("cls", "mean", "cls+mean"):
        p = fit_arrow(tr, kind)
        single, paired = arrow_scores(p, feat(va, "fwd", kind), feat(va, "rev", kind))
        us, up = arrow_scores(p, feat(ucf, "fwd", kind), feat(ucf, "rev", kind))
        res[kind] = {"ssv2_single": ci(single), "ssv2_paired": ci(paired), "ucf_single": ci(us), "ucf_paired": ci(up)}
        pw = fit_arrow(tr, kind, "full", "fullrev")
        s, pr = arrow_scores(pw, feat(va, "full", kind), feat(va, "fullrev", kind))
        res[kind].update(ssv2_full_single=ci(s), ssv2_full_paired=ci(pr))
    by_class = {}
    # classes never seen by the probe: 6 folds over classes
    fold = np.random.default_rng(0).permutation(174) % 6
    single, paired = np.zeros(len(va["labels"])), np.zeros(len(va["labels"]))
    for k in range(6):
        p, te = fit_arrow(tr, mask=fold[tr["labels"]] != k), fold[va["labels"]] == k
        single[te], paired[te] = arrow_scores(p, feat(va, "fwd")[te], feat(va, "rev")[te])
        # for the per-class numbers, train-split videos of these classes are unseen too
        tt = fold[tr["labels"]] == k
        extra = arrow_scores(p, feat(tr, "fwd")[tt], feat(tr, "rev")[tt])[0]
        for c in np.flatnonzero(fold == k):
            by_class[c] = np.r_[single[va["labels"] == c], extra[tr["labels"][tt] == c]]
    res["cls"].update(unseen_single=ci(single), unseen_paired=ci(paired))
    per_single = {NAMES[c]: float(by_class[c].mean()) for c in range(174)}
    res["per_class_single_unseen"] = per_single
    res["per_class_n"] = {NAMES[c]: len(by_class[c]) for c in range(174)}
    METRICS["arrow"] = res

    rows = [("SSv2, new videos", "cls", "ssv2_single"), ("SSv2, classes the probe never saw", "cls", "unseen_single"),
            ("SSv2, whole video instead of 2.6 s", "cls", "ssv2_full_single"), ("SSv2, mean of patches", "mean", "ssv2_single"),
            ("UCF101 (no UCF training)", "cls", "ucf_single"), ("UCF101, mean of patches", "mean", "ucf_single")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 1.05})
    y = np.arange(len(rows))[::-1]
    for key, c, l in (("single", BLUE, "one clip: forward or reversed?"), ("paired", ORANGE, "both versions: which is reversed?")):
        dots(ax, y, [np.array(res[k][v.replace("single", key)]) * 100 for _, k, v in rows], c, l)
    ax.axvline(50, color="#888", lw=1, ls="--")
    ax.set(yticks=y, yticklabels=[r[0] for r in rows], xlim=(45, 101), xlabel="Accuracy (%)",
           title="Can a linear probe tell the arrow of time?")
    ax.legend(loc="upper center", bbox_to_anchor=(.4, -.12))
    s = np.array([per_single[n] for n in NAMES]) * 100
    o = np.argsort(s, kind="stable")
    pick = np.r_[o[:12], o[-12:]]
    yy = np.r_[np.arange(12), np.arange(12) + 13]
    ax2.hlines(yy, 50, s[pick], color="#d5d5d5", lw=1.5)
    ax2.plot(s[pick], yy, "o", color=BLUE, ms=6.5, mec="white")
    ax2.axvline(50, color="#888", lw=1, ls="--")
    ax2.set(yticks=yy, xlabel="Accuracy, class unseen by the probe (%)", title="Least and most time-directed classes", xlim=(25, 103))
    ax2.set_yticklabels([NAMES[i] if len(NAMES[i]) < 58 else NAMES[i][:55] + "..." for i in pick], fontsize=8)
    save(fig, "06_arrow_of_time_probe")


# ------------------------------------------------------- 6. 174-way classification
def classify(log=False):      # log=True adds the three probes to results/results.csv (done once)
    from src.utils.metrics import log_result, track_compute
    tr, va = data("train"), data("val")
    y, focus = va["labels"], np.isin(va["labels"], [c for p in MIRROR for c in p[:2]])
    variants = [("fwd", "original"), ("hflip", "mirrored"), ("shift", "shifted ≤0.5 s"), ("rev", "reversed"),
                ("shuffle", "shuffled"), ("static", "one frame")]
    res, flows = {}, {}
    partner = {a: b for a, b, _ in MIRROR} | {b: a for a, b, _ in MIRROR}
    for kind in ("cls", "mean", "cls+mean"):
        with track_compute() as comp:
            p = Probe(feat(tr, "fwd", kind), tr["labels"])
        L = {v: p.logits(feat(va, v, kind)) for v, _ in variants}
        res[kind] = {v: ci(L[v].argmax(1) == y) for v, _ in variants}
        top5 = float((np.argsort(-L["fwd"], 1)[:, :5] == y[:, None]).any(1).mean())
        for v in ("fwd", "rev"):
            pred, t = L[v].argmax(1)[focus], np.array([partner[c] for c in y[focus]])
            flows.setdefault(kind, {})[v] = {"own": ci(pred == y[focus]), "partner": ci(pred == t)}
            if kind == "mean":
                flows.setdefault("per_pair", {})[v] = {
                    n: [float((pred[np.isin(y[focus], (a, b))] == q[np.isin(y[focus], (a, b))]).mean()) for q in (y[focus], t)]
                    for a, b, n in MIRROR}
        if log:
            log_result({"dataset": "ssv2", "feature": kind, "head": "linear", "weight_decay": p.lam, "seed": C.CFG["seed"],
                        "top1": 100 * res[kind]["fwd"][0], "top5": 100 * top5,
                        "trainable_params": p.w.numel() + p.b.numel(), "peak_gpu_mem_mb": comp["peak_gpu_mem_mb"],
                        "train_time_s": comp["time_s"], "config": "src/explore/config.yaml",
                        "notes": f"L-BFGS logistic regression; subset: {len(tr['labels'])} train / {len(y)} val clips, 174 classes; time includes L2 search"})
    METRICS["classify"] = {"top1": res, "mirror_flow": flows}

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"wspace": .75})
    for k, (kind, c, l) in enumerate((("cls", BLUE, "CLS"), ("mean", AQUA, "Mean patches"))):
        s = 100 * np.array([res[kind][v] for v, _ in variants]); x = np.arange(len(variants)) + (k - .5) * .36
        ax.bar(x, s[:, 0], .34, color=c, label=l)
        ax.errorbar(x, s[:, 0], [s[:, 0] - s[:, 1], s[:, 2] - s[:, 0]], fmt="none", ecolor="#555", lw=1)
        for xx, v in zip(x, s): ax.text(xx, v[2] + .4, f"{v[0]:.0f}", ha="center", fontsize=8.5)
    ax.set(xticks=range(len(variants)), ylabel="Top-1 accuracy (%)", title="174-way SSv2 probe, trained on forward clips")
    ax.set_xticklabels([n.replace(" ", "\n", 1) for _, n in variants]); ax.grid(axis="x", visible=False); ax.legend()
    pp = flows["per_pair"]; names = sorted(pp["rev"], key=lambda n: pp["rev"][n][1]); yy = np.arange(len(names))
    f, r = (100 * np.array([pp[v][n][1] for n in names]) for v in ("fwd", "rev"))
    ax2.hlines(yy, f, r, color="#d5d5d5", lw=1.5)
    ax2.plot(f, yy, "o", color=BLUE, ms=6.5, mec="white", label="played forwards")
    ax2.plot(r, yy, "o", color=ORANGE, ms=6.5, mec="white", label="played backwards")
    ax2.set(yticks=yy, yticklabels=names, xlabel="Clips predicted as the time-mirror class (%), out of 174 classes",
            title="Predicted as the mirror class (mean patches)")
    ax2.legend(loc="lower right")
    save(fig, "07_classification_under_reversal")


# ---------------------------------------------------------------- 7. by layer
def layers():
    tr, va = data("train"), data("val")
    res = {"arrow": [], "cos": [], "pair_fwd": [], "pair_rev": []}
    g = np.arange(len(tr["labels"])); rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(g, 4000, replace=False))
    for l in range(24):
        F, R, Vf, Vr = (d[f"{v}/layers"][:, l].astype(np.float32) for d, v in ((tr, "fwd"), (tr, "rev"), (va, "fwd"), (va, "rev")))
        p = Probe(np.r_[F[sub], R[sub]], np.r_[np.zeros(len(sub)), np.ones(len(sub))], np.r_[sub, sub])
        res["arrow"].append(float(arrow_scores(p, Vf, Vr)[0].mean()))
        mu = F.mean(0); res["cos"].append(float(cos(Vf - mu, Vr - mu).mean()))
        af, ar = [], []
        for a, b, _ in MIRROR:
            s, t = np.isin(tr["labels"], (a, b)), np.isin(va["labels"], (a, b))
            q = Probe(F[s], (tr["labels"][s] == a).astype(int)); yy = (va["labels"][t] == a).astype(int)
            af.append(q.acc(Vf[t], yy)); ar.append(q.acc(Vr[t], yy))
        res["pair_fwd"].append(float(np.mean(af))); res["pair_rev"].append(float(np.mean(ar)))
    METRICS["layers"] = res
    x = np.arange(1, 25)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.7))
    axes[0].plot(x, res["cos"], color=BLUE, lw=2); axes[0].set(title="Similarity of a clip and its reversal", ylabel="Centred cosine")
    axes[1].plot(x, 100 * np.array(res["arrow"]), color=BLUE, lw=2); axes[1].set(title="Arrow-of-time probe", ylabel="Accuracy (%)")
    axes[2].plot(x, 100 * np.array(res["pair_fwd"]), color=BLUE, lw=2, label="played forwards")
    axes[2].plot(x, 100 * np.array(res["pair_rev"]), color=ORANGE, lw=2, label="played backwards")
    axes[2].set(title="Mirror-pair probes, mean of 17 pairs", ylabel="Accuracy vs original label (%)"); axes[2].legend()
    for ax in axes: ax.set_xlabel("Block (CLS token read after it)")
    for ax in axes[1:]: ax.axhline(50, color="#888", lw=1, ls="--")
    save(fig, "08_by_layer")


# ------------------------------------------------- 8. local motion vs global order
def blocks():
    tr, va, bl = data("train"), data("val"), data("blocks")
    m = np.isin(va["labels"], list(C.focus_classes()))
    assert (va["paths"][m] == bl["paths"]).all()
    get = lambda v: feat(bl, v) if f"{v}/cls" in bl else feat(va, v)[m]
    lab, mu = bl["labels"], feat(tr, "fwd").mean(0)
    parr = fit_arrow(tr)
    probes = [(a, b, Probe(feat(tr, "fwd")[np.isin(tr["labels"], (a, b))], (tr["labels"][np.isin(tr["labels"], (a, b))] == a).astype(int)))
              for a, b, _ in MIRROR]
    def score(v):
        X = get(v); ok = []
        for a, b, p in probes:
            t = np.isin(lab, (a, b)); ok.append((p.logits(X[t]).argmax(1) == (lab[t] == a)))
        return {"cos": ci(cos(get("fwd") - mu, X - mu)), "p_rev": ci(parr.margin(X) > 0), "own": ci(np.concatenate(ok))}
    res = {v: score(v) for v in ["fwd", "rev", "shuffle"] + [f"{k}{w}" for k in ("localrev", "blockrev") for w in (2, 4, 8)]}
    METRICS["blocks"] = res
    W = [1, 2, 4, 8, 16]
    local = ["fwd", "localrev2", "localrev4", "localrev8", "rev"]
    glob = ["rev", "blockrev2", "blockrev4", "blockrev8", "fwd"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, t, yl in ((axes[0], "cos", "Similarity to the original", "Centred cosine"),
                           (axes[1], "p_rev", "Arrow probe says \"reversed\"", "Clips (%)"),
                           (axes[2], "own", "Mirror-pair probes (17 pairs)", "Accuracy vs original label (%)")):
        k = 1 if key == "cos" else 100
        for vs, c, l in ((local, BLUE, "blocks in order, each played backwards"), (glob, ORANGE, "blocks in reverse order, each played forwards")):
            s = k * np.array([res[v][key] for v in vs])
            ax.fill_between(range(5), s[:, 1], s[:, 2], color=c, alpha=.15, lw=0); ax.plot(range(5), s[:, 0], "o-", color=c, lw=2, label=l)
        ax.axhline(k * res["shuffle"][key][0], color=GRAY, lw=1.5, ls=":", label="random order")
        ax.set(xticks=range(5), xticklabels=W, xlabel="Block length (frames, 1 frame = 1/6 s)", title=t, ylabel=yl)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(.5, 0))
    save(fig, "09_local_motion_vs_global_order")


# ------------------------------------------------------ 9. patch tokens over time
def frames():
    tr, va = data("train"), data("val")
    res = {"arrow": [], "cos_same_content": []}
    for t in range(C.T):
        a, b = (tr[f"{v}/frames"][:, t].astype(np.float32) for v in ("fwd", "rev"))
        g = np.arange(len(a)); p = Probe(np.r_[a, b], np.r_[0 * g, 0 * g + 1], np.r_[g, g])
        va0, va1 = (va[f"{v}/frames"][:, t].astype(np.float32) for v in ("fwd", "rev"))
        res["arrow"].append(ci(arrow_scores(p, va0, va1)[0]))
        # same image, seen at position t going forwards and 15 - t going backwards
        s = C.T - 1 - t
        mu0, mu1 = a.mean(0), tr["rev/frames"][:, s].astype(np.float32).mean(0)
        res["cos_same_content"].append(ci(cos(va0 - mu0, va["rev/frames"][:, s].astype(np.float32) - mu1)))
    METRICS["frames"] = res
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9)); x = np.arange(1, 17)
    for ax, key, k in ((axes[0], "arrow", 100), (axes[1], "cos_same_content", 1)):
        s = k * np.array(res[key]); ax.fill_between(x, s[:, 1], s[:, 2], color=BLUE, alpha=.15, lw=0); ax.plot(x, s[:, 0], "o-", color=BLUE, lw=2)
    c = METRICS.get("arrow", {}).get("cls", {}).get("ssv2_single")
    if c: axes[0].axhline(100 * c[0], color=ORANGE, lw=1.5); axes[0].text(1, 100 * c[0] + .7, "CLS token", color="#555")
    axes[0].axhline(50, color="#888", lw=1, ls="--")
    axes[0].set(title="Arrow of time from one frame's tokens", ylabel="Accuracy (%)", xlabel="Position in the clip (tokens see frames 1..t)")
    axes[1].set(title="Same image, past context vs future context", ylabel="Centred cosine (position mean removed)", xlabel="Frame of the original clip")
    save(fig, "10_patch_tokens_over_time")


# ------------------------------------------------------------- 10. example clips
def examples():
    """Clips whose 174-way prediction flips to the mirror class, and clips where it does not."""
    from src.data.video import load_clip
    tr, va = data("train"), data("val")
    p = Probe(feat(tr, "fwd", "cls+mean"), tr["labels"])
    soft = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
    pf, pr = (soft(p.logits(feat(va, v, "cls+mean"))) for v in ("fwd", "rev"))
    lab = va["labels"]
    partner = {a: b for a, b, _ in MIRROR} | {b: a for a, b, _ in MIRROR}
    pair_of = {c: k for k, (a, b, _) in enumerate(MIRROR) for c in (a, b)}
    cand = np.array([i for i in range(len(lab)) if lab[i] in partner and pf[i].argmax() == lab[i]])
    tgt = np.array([partner[lab[i]] for i in cand])
    flip = pf[cand, lab[cand]] * pr[cand, tgt]
    stay = pf[cand, lab[cand]] * pr[cand, lab[cand]]
    chosen, used = [], set()
    for score in (flip, stay):
        got = 0
        for j in np.argsort(-score):
            if pair_of[lab[cand[j]]] not in used and got < 3:
                used.add(pair_of[lab[cand[j]]]); chosen.append(cand[j]); got += 1
    fig, axes = plt.subplots(len(chosen), 8, figsize=(13, 1.95 * len(chosen)))
    for row, i in zip(axes, chosen):
        _, show = load_clip(va["paths"][i], C.T, 224, target_fps=C.MODEL_CFG["target_fps"], return_display=True)
        for ax, t in zip(row, np.linspace(0, 15, 8).round().astype(int)):
            ax.imshow(show[t]); ax.axis("off")
        desc = lambda q: f"{NAMES[q.argmax()]} ({100 * q.max():.0f}%)"
        row[0].set_title(f"forwards: {desc(pf[i])}     backwards: {desc(pr[i])}", loc="left", fontsize=9)
    fig.suptitle("Predictions for clips played both ways. Top three: most convincing flips. Bottom three: reversal ignored",
                 x=.125, ha="left", y=.93)
    save(fig, "11_example_clips")


EXPERIMENTS = dict(invariance=invariance, original=original, pairs=pairs, arrow=arrow,
                   classify=classify, layers=layers, blocks=blocks, frames=frames, examples=examples)

if __name__ == "__main__":
    out = C.FIGURES / "metrics.json"
    if out.exists():
        METRICS.update(json.loads(out.read_text()))
    for name in sys.argv[1:] or EXPERIMENTS:
        EXPERIMENTS[name]()
        out.write_text(json.dumps(METRICS, indent=1))
