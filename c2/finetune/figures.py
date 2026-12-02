"""Report figures for the C2 fine-tuning method.

    python -m c2.finetune.figures --hw colab-t4

Writes report/figures/c2_finetune_*.{pdf,png}. Each figure is drawn only when the rows it needs
exist. Accuracy per (config, seed) is the mean over reps; "paired Δ" is the per-seed difference.
  c2_finetune_depth         S1: accuracy vs number of fine-tuned blocks, one line per backbone LR,
                            the frozen head as the 0-block point
  c2_finetune_lpft          the S0-S3 story, paired Δ vs the frozen head per seed: naive full
                            fine-tune, partial fine-tune, LP only, LP-FT (dog-deer marked)
  c2_finetune_dynamics      train loss and val accuracy per epoch: naive full fine-tune vs LP-FT
  c2_finetune_ablation      S3: each augmentation / regularization / LP-FT knob, paired Δ vs base
  c2_finetune_acc_vs_time   every tuning config vs Massimo's frozen and Ammar's PEFT configs
  c2_finetune_size          what fine-tuning adds over LP only at each backbone size, on the
                            tuning seeds vs the report seeds (the ceiling effect)
  c2_finetune_report_pairs  report seeds per class pair: best, ViT-S LP-FT, naive full fine-tune,
                            next to Massimo's frozen best and fast
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from c2.finetune import configs  # noqa: E402
from c2.finetune.run import LOCAL_RESULTS_DIR, PERSON, REPORT_HW, RESULTS_DIR, SEED_SETS  # noqa: E402
from c2.finetune.select import (DEFAULT_RESULTS, load_results, paired, per_seed,  # noqa: E402
                                select, summarize_configs)
from common import plots  # noqa: E402
from common.sweep import hw_of  # noqa: E402

COLOR = plots.METHOD_COLORS["c2_finetune"]
TUNE = SEED_SETS["tune"]
REPORT = SEED_SETS["report"]
TUNE_LABEL = "tuning seeds 0–4"
ACC_LABEL = "validation accuracy (%)"
DEFAULT_CURVES = [f"{RESULTS_DIR}/{PERSON}_c2_curves.csv",
                  f"{LOCAL_RESULTS_DIR}/{PERSON}_c2_curves.csv"]
HARD_SEED = 3  # dog-deer, the one hard tuning pair
DEPTH_BLOCKS = {"head": 0, "last1": 1, "last2": 2, "last4": 4, "full": 12}
SIZE_LABELS = {"vitti": "ViT-Ti", "vits": "ViT-S", "vitb": "ViT-B"}
# (label, config, reference) for the S0-S3 story, all paired against the frozen head.
LPFT_STEPS = [
    ("naive full fine-tune (S0)", "s0_full"),
    ("last 4 blocks, LR 1e-4 (S1)", "s1_last4_lr0.0001"),
    ("LP only: log. reg. head, no fine-tuning (S3)", "s3_lp_only"),
    ("LP-FT: LP → last 4 blocks (S2)", "s2_last4_lplr"),
    ("LP-FT: LP → full model (S2)", "s2_full_lplr"),
]
LPFT_REF = "s0_head"
DYNAMICS_CONFIGS = [("naive full fine-tune", "s0_full"), ("LP-FT, last 4 blocks", "s2_last4_lplr"),
                    ("LP-FT, full model", "s2_full_lplr")]
ABLATION_BASE = "s2_last4_lplr"
ABLATION_LABELS = {
    "s3_lp_only": "no fine-tuning (LP only)", "s3_lpC0.1": "LP C = 0.1", "s3_lpC1": "LP C = 1",
    "s3_e20": "20 epochs", "s3_lr3e-5": "LR 3e-5", "s3_flip": "flip", "s3_flipcrop": "flip + crop",
    "s3_ra": "RandAugment (2, 9)", "s3_mixup": "mixup α = 1", "s3_ls": "label smoothing 0.1",
    "s3_dp": "drop-path 0.1",
}
# Per size: (LP-FT, LP only) on the tuning seeds and on the report seeds, same preprocessing.
SIZE_PAIRS = {
    "vitti": (("s4_last1", "s3_lp_only"), ("best", "lp_vitti")),
    "vits": (("s5_vits_last4_crop1", "s6_vits_lp_only_crop1"), ("lpft_vits", "lp_vits")),
    "vitb": (("s4_vitb_last4", "s4_vitb_lp_only"), ("lpft_vitb", "lp_vitb")),
}
# Other people's C2 rows drawn next to ours: (csv, method key in plots, label).
TEAM = [("results/massimo.csv", "c2_frozen_features", "frozen features (Massimo)"),
        ("results/ammar.csv", "c2_peft", "PEFT (Ammar)")]


def _team_rows(path, hw, seeds):
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d = d[(d["challenge"] == "c2") & d["seed"].isin(seeds) & (d["notes"].map(hw_of) == hw)]
    return d if not d.empty else None


def _seed_acc(df, hw, seeds):
    """(config x seed) accuracy in %, reps averaged."""
    return per_seed(df, seeds, hw).pivot(index="seed", columns="config_id", values="val_acc") * 100


def fig_depth(summary, outdir):
    lrs = configs.S1_LR_BACKBONE
    if LPFT_REF not in summary.index or not all(
            f"s1_{d}_lr{lr:g}" in summary.index for d in configs.S1_DEPTHS for lr in lrs):
        return None
    head = summary.loc[LPFT_REF, "acc_mean"] * 100
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    x = [DEPTH_BLOCKS[d] for d in configs.S1_DEPTHS]
    for i, lr in enumerate(lrs):
        s = summary.loc[[f"s1_{d}_lr{lr:g}" for d in configs.S1_DEPTHS]]
        ax.plot([0] + x, [head] + list(s["acc_mean"] * 100), marker="o", color=plots.SERIES[i],
                label=f"backbone LR {lr:g}")
    ax.axhline(head, color=plots.NEUTRAL, linewidth=1, linestyle="--",
               label=f"frozen head (S0): {head:.2f}%")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0, 1, 2, 4, 12], ["0\n(head)", "1", "2", "4", "12\n(full)"])
    ax.set(xlabel="fine-tuned transformer blocks (ViT-Ti has 12)", ylabel=ACC_LABEL,
           title=f"C2 fine-tuning, S1: how many blocks to train ({TUNE_LABEL})")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return plots.save(fig, "c2_finetune_depth", outdir)


def fig_lpft(acc, outdir):
    steps = [(lab, cid) for lab, cid in LPFT_STEPS if cid in acc and acc[cid].count() == len(TUNE)]
    if LPFT_REF not in acc or not steps:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(steps))[::-1]
    for yi, (_, cid) in zip(y, steps):
        d = acc[cid] - acc[LPFT_REF]
        ax.barh(yi, d.mean(), color=COLOR if d.mean() > 0 else plots.NEUTRAL, height=0.6)
        easy = d.drop(HARD_SEED)
        ax.plot(easy, [yi] * len(easy), "o", color=plots.TEXT, markersize=4, alpha=0.6,
                label="other pairs" if yi == y[0] else None)
        ax.plot(d[HARD_SEED], yi, "D", markerfacecolor="white", markeredgecolor=plots.TEXT,
                markersize=6, label="dog–deer (hardest pair)" if yi == y[0] else None)
        ax.annotate(f"{d.mean():+.2f}", (max(d.max(), 0), yi), xytext=(6, -3),
                    textcoords="offset points", fontsize=8, color=plots.TEXT)
    ax.set_yticks(y, [lab for lab, _ in steps])
    ax.axvline(0, color=plots.TEXT_SECONDARY, linewidth=1)
    ax.set(xlabel="paired Δ accuracy vs frozen head (pp); bar = mean over 5 pairs",
           title=f"C2 fine-tuning on ViT-Ti: naive vs LP-FT ({TUNE_LABEL})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    fig.tight_layout()
    return plots.save(fig, "c2_finetune_lpft", outdir)


def fig_dynamics(curves, hw, outdir):
    c = curves[(curves["hw"] == hw) & curves["config_id"].isin([cid for _, cid in DYNAMICS_CONFIGS])]
    if c.empty:
        return None
    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, (lab, cid) in enumerate(DYNAMICS_CONFIGS):
        g = c[c["config_id"] == cid].groupby("epoch")
        if not len(g):
            continue
        m = g[["train_loss", "val_acc"]].mean()
        ax_l.plot(m.index, m["train_loss"], marker="o", markersize=4, color=plots.SERIES[i], label=lab)
        ax_a.plot(m.index, m["val_acc"] * 100, marker="o", markersize=4, color=plots.SERIES[i],
                  label=lab)
    ax_l.set(xlabel="epoch", ylabel="training loss (log scale)", yscale="log",
             title="Training loss (mean over pairs)")
    ax_a.set(xlabel="epoch", ylabel=ACC_LABEL, title="Validation accuracy (mean over pairs)")
    ax_a.legend(loc="lower right")
    fig.suptitle(f"C2 fine-tuning ViT-Ti: training dynamics ({TUNE_LABEL}, 1 run each)",
                 fontsize=11)
    fig.tight_layout()
    return plots.save(fig, "c2_finetune_dynamics", outdir)


def fig_ablation(df, hw, outdir):
    have = set(summarize_configs(df, TUNE, hw).index)
    ids = [c for c in configs.STAGES.get("s3", {}) if c in have]
    if ABLATION_BASE not in have or not ids:
        return None
    res = sorted(((c, paired(df, c, ABLATION_BASE, TUNE, hw)) for c in ids),
                 key=lambda t: t[1]["mean_diff_pp"])
    d = np.array([r["mean_diff_pp"] for _, r in res])
    err = np.array([np.std(list(r["per_seed"].values())) for _, r in res])
    y = np.arange(len(res))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(y, d, xerr=err, color=[COLOR if v > 0 else plots.NEUTRAL for v in d],
            capsize=3, error_kw={"elinewidth": 1})
    ax.set_yticks(y, [f"{ABLATION_LABELS.get(c, c)}  ({r['wins']}/{r['n']})" for c, r in res])
    ax.axvline(0, color=plots.TEXT_SECONDARY, linewidth=1)
    ax.set(xlabel="paired Δ accuracy vs LP-FT base (pp)")
    ax.set_title(f"C2 fine-tuning, S3: one change at a time on LP → last 4 ({TUNE_LABEL})\n"
                 "bars: mean ± std of per-pair differences; pairs won in brackets", fontsize=10)
    fig.tight_layout()
    return plots.save(fig, "c2_finetune_ablation", outdir)


def fig_acc_vs_time(summary, hw, outdir):
    if len(summary) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for path, method, label in TEAM:
        d = _team_rows(path, hw, TUNE)
        if d is None:
            continue
        d = d.assign(time=d["train_time_s"] + d["infer_time_s"])
        g = d.groupby(["config_id", "seed"])[["val_acc", "time"]].mean().groupby("config_id")
        s = g.mean()[g.size() == len(TUNE)]
        kw = plots.method_marker_kw(method)
        ax.scatter(s["time"], s["val_acc"] * 100, marker=kw["marker"], facecolors="white",
                   edgecolors=kw["color"], s=22, alpha=0.7, label=label)
    kw = plots.method_marker_kw("c2_finetune")
    ctl = summary.index.isin(configs.CONTROLS)
    ax.scatter(summary["time_mean"][~ctl], summary["acc_mean"][~ctl] * 100, marker=kw["marker"],
               facecolors=COLOR, edgecolors=plots.TEXT, linewidths=0.5, s=28, zorder=3,
               label="fine-tuning (ours)")
    best, fast = select(summary[~ctl])
    top = summary[~ctl]["acc_mean"].idxmax()
    marks = [("best = fast", best, (-4, 40))] if best == fast else \
        [("best", best, (-4, 40)), ("fast", fast, (-4, -45))]
    marks.append(("top tuning config", top, (30, 25)))
    for name, cid, offset in marks:
        r = summary.loc[cid]
        ax.annotate(f"{name}: {cid}", (r.time_mean, r.acc_mean * 100), xytext=offset,
                    textcoords="offset points", fontsize=7.5, color=plots.TEXT,
                    arrowprops={"arrowstyle": "-", "color": plots.TEXT_SECONDARY, "lw": 0.8})
    ax.set_xscale("log")
    lo = 96
    ax.set_ylim(lo, 100.3)
    ax.text(0.01, 0.01, f"axis starts at {lo}%: lower configs not shown", transform=ax.transAxes,
            fontsize=7.5, color=plots.TEXT_SECONDARY)
    ax.set(xlabel="train + inference time per problem instance (s, log scale)", ylabel=ACC_LABEL,
           title=f"C2 accuracy vs time, every tuning config ({TUNE_LABEL})")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return plots.save(fig, "c2_finetune_acc_vs_time", outdir)


def fig_size(df, hw, outdir):
    acc_t, acc_r = _seed_acc(df, hw, TUNE), _seed_acc(df, hw, REPORT)
    rows = []
    for size, ((ft_t, lp_t), (ft_r, lp_r)) in SIZE_PAIRS.items():
        for label, acc, ft, lp in (("tuning seeds 0–4", acc_t, ft_t, lp_t),
                                   ("report seeds 10–19", acc_r, ft_r, lp_r)):
            if ft in acc and lp in acc:
                rows.append((size, label, (acc[ft] - acc[lp]).dropna(),
                             paired(df, ft, lp, TUNE if acc is acc_t else REPORT, hw)))
    if not rows:
        return None
    sizes = list(SIZE_PAIRS)
    labels = ["tuning seeds 0–4", "report seeds 10–19"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    w = 0.36
    for j, label in enumerate(labels):
        color = plots.NEUTRAL if j == 0 else COLOR
        for size, lab, d, r in rows:
            if lab != label:
                continue
            x = sizes.index(size) + (j - 0.5) * w
            ax.bar(x, d.mean(), width=w * 0.92, color=color,
                   label=label if size == next(s for s, l, *_ in rows if l == label) else None)
            ax.plot(np.full(len(d), x) + np.linspace(-w / 4, w / 4, len(d)), d, "o",
                    color=plots.TEXT, markersize=3, alpha=0.55)
            ax.annotate(f"{d.mean():+.2f}\n{r['wins']}/{r['n']}, p={r['wilcoxon_p']:.2f}",
                        (x, max(d.max(), d.mean(), 0)), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=7, color=plots.TEXT)
    ax.axhline(0, color=plots.TEXT_SECONDARY, linewidth=1)
    ax.set_xticks(range(len(sizes)), [SIZE_LABELS[s] for s in sizes])
    ax.set_ylim(top=ax.get_ylim()[1] + 0.4)
    ax.set(ylabel="LP-FT − LP only, paired Δ (pp)",
           title="What fine-tuning adds over a frozen linear probe, per backbone\n"
                 "(same backbone and preprocessing; dots = class pairs; wins/pairs, Wilcoxon p)")
    ax.title.set_fontsize(10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return plots.save(fig, "c2_finetune_size", outdir)


def fig_report_pairs(df, hw, outdir):
    acc = _seed_acc(df, hw, REPORT)
    if "best" not in acc or acc["best"].count() < len(REPORT):
        return None
    series = [("best = fast: ViT-Ti, LP → last block", "best", "o", plots.SERIES[0]),
              ("ViT-S, LP → last 4 blocks", "lpft_vits", "s", plots.SERIES[1]),
              ("naive full fine-tune, ViT-Ti", "naive_full", "^", plots.SERIES[2])]
    m = _team_rows("results/massimo.csv", hw, REPORT)
    ref = {}
    if m is not None:
        for name in ("best", "fast"):
            r = m[m["config_id"] == name].groupby("seed")["val_acc"].mean() * 100
            if r.count() == len(REPORT):
                ref[name] = r
    pairs = df[(df["challenge"] == "c2") & df["seed"].isin(REPORT)].drop_duplicates("seed") \
        .set_index("seed")["class_pair"]
    order = acc["best"].sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for label, cid, marker, color in series:
        if cid in acc and acc[cid].count() == len(REPORT):
            ax.plot(acc[cid].loc[order], y, marker, color=color, markersize=7, linestyle="none",
                    label=f"{label}: {acc[cid].mean():.2f}%")
    for name, marker in (("best", "D"), ("fast", "v")):
        if name in ref:
            ax.plot(ref[name].loc[order], y, marker, markerfacecolor="none",
                    markeredgecolor=plots.TEXT_SECONDARY, markersize=7, linestyle="none",
                    label=f"frozen {name} (Massimo): {ref[name].mean():.2f}%")
    ax.set_yticks(y, [f"{pairs[s]} ({s})" for s in order])
    ax.set_xlabel(ACC_LABEL)
    ax.set_title("C2 fine-tuning, report seeds 10–19, per class pair", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.5)
    fig.tight_layout()
    return plots.save(fig, "c2_finetune_report_pairs", outdir)


def main(argv=None):
    p = argparse.ArgumentParser(description="Draw the C2 fine-tuning report figures.")
    p.add_argument("--hw", default=REPORT_HW)
    p.add_argument("--results", nargs="+", default=DEFAULT_RESULTS)
    p.add_argument("--curves", nargs="+", default=DEFAULT_CURVES)
    p.add_argument("--outdir", default="report/figures")
    a = p.parse_args(argv)

    plots.apply_style()
    df = load_results(a.results)
    stage_ids = [c for s in configs.STAGES.values() for c in s]
    summary = summarize_configs(df, TUNE, a.hw)
    summary = summary[summary.index.isin(stage_ids)]
    acc = _seed_acc(df, a.hw, TUNE)
    made = [fig_depth(summary, a.outdir), fig_lpft(acc, a.outdir)]
    curves = [c for c in a.curves if os.path.exists(c)]
    if curves:
        made.append(fig_dynamics(pd.concat([pd.read_csv(c) for c in curves]), a.hw, a.outdir))
    made += [fig_ablation(df, a.hw, a.outdir), fig_acc_vs_time(summary, a.hw, a.outdir),
             fig_size(df, a.hw, a.outdir), fig_report_pairs(df, a.hw, a.outdir)]
    for paths in made:
        if paths:
            print("wrote", paths[1])


if __name__ == "__main__":
    main()
