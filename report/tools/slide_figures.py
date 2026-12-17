"""Slide graphics for the 12-minute presentation (report/SLIDES_PLAN.md), drawn from the committed metrics.

Usage: .venv/bin/python report/tools/slide_figures.py
Writes results/figures/slide_*.png (16:9-friendly, 200 dpi, white background), and label_changes.png, the same
label-change matrices without the slide headline, for report Section 6.1 (outline Figure 3).

Colour carries one meaning across the deck (default palette of the dataviz method, validated with its script):
the original text is blue, MADLAD's translation orange, NLLB-600M's aqua. Orange and aqua are below 3:1 contrast
on white, so every mark in those colours is labelled directly. Model types (pooled vs per language) use violet and
green, validated as a pair. Sequential counts use one blue ramp. Text is always dark grey, never a series colour.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MET = ROOT / "results" / "metrics"
OUT = ROOT / "results" / "figures"

ORIG, MADLAD, NLLB = "#257de0", "#f47230", "#00b894"
POOLED, PERLANG = "#6a4ce2", "#008a17"
OTHER = "#b8b8b8"                       # context bars (systems we did not use), not a series
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"]

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 19, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 200,
    "text.color": TEXT,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("->", (OUT / name).relative_to(ROOT))


def score(df, exp, lang, variant, metric="macro_f1"):
    r = df[(df.experiment == exp) & (df.lang == lang) & (df.variant == variant) & (df.metric == metric)].iloc[0]
    return r.value, r.get("ci_low", np.nan), r.get("ci_high", np.nan)


def pair(df, exp, lang, variant, compared_to, metric="delta_macro_f1"):
    r = df[(df.experiment == exp) & (df.lang == lang) & (df.variant == variant) & (df.compared_to == compared_to)
           & (df.metric == metric)].iloc[0]
    return r.value, r.ci_low, r.ci_high


# 1. MT systems: major-error rate ------------------------------------------------------------------------------
def mt_errors():
    d = pd.read_csv(ROOT / "data/translations/mt_comparison/comparison_qwen3.8-27b.csv")
    d = d[d.lang == "all"].set_index("system")
    names = {"madlad3b": "MADLAD-400 3B", "gemma4-12b": "Gemma 4 12B (LLM)", "nllb3.3b": "NLLB-200 3.3B",
             "nllb600m": "NLLB-200 600M"}
    colors = {"madlad3b": MADLAD, "nllb600m": NLLB}
    order = d.sort_values("major_rate").index.tolist()
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, s in enumerate(order):
        r = d.loc[s]
        ax.barh(i, r.major_rate * 100, height=0.55, color=colors.get(s, OTHER), zorder=2)
        ax.errorbar(r.major_rate * 100, i, xerr=[[100 * (r.major_rate - r.major_ci_low)], [100 * (r.major_ci_high - r.major_rate)]],
                    fmt="none", ecolor=TEXT2, elinewidth=1.5, capsize=4, zorder=3)
        used = "  (used)" if s in colors else ""
        ax.text(100 * r.major_ci_high + 1, i, f"{r.major_rate:.1%}{used}", va="center", fontsize=14, color=TEXT)
    ax.set_yticks(range(len(order)), [names.get(s, s) for s in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.set_xlabel("translations with a major meaning error (%), 200 sentences, 95% Wilson interval")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    fig.suptitle("MADLAD makes a third as many major errors as NLLB-600M", x=0.01, ha="left", fontsize=19,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "slide_mt_errors.png")


# 2. Accuracy on originals vs translations (per-language XLM-R) ----------------------------------------------------
def accuracy():
    s = pd.read_csv(MET / "classification_scores.csv")
    rows = [("Original", "xlmr-{l}", "orig", ORIG, "o"),
            ("MADLAD translation", "xlmr-{l}", "mt-madlad3b", MADLAD, "o"),
            ("NLLB-600M translation", "xlmr-{l}", "mt-nllb600m", NLLB, "o"),
            ("Trained on MADLAD English,\nreads MADLAD", "xlmr-tt-madlad3b-{l}", "mt-madlad3b", MADLAD, "s")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
    for ax, (lang, title) in zip(axes, [("CZ", "Czech"), ("SL", "Slovenian")]):
        for i, (label, exp, var, c, mk) in enumerate(rows):
            v, lo, hi = score(s, exp.format(l=lang.lower()), lang, var)
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt=mk, color=c, ms=11, elinewidth=2.5, capsize=0,
                        mec="white", mew=1.5, zorder=3)
            ax.text(hi + 0.004, i, f"{v:.3f}", va="center", fontsize=14, color=TEXT)
        ax.axhline(2.5, color=GRID, lw=1.5)
        ax.set_title(title, fontsize=17)
        ax.set_xlim(0.56, 0.78)
        ax.xaxis.grid(True, color=GRID, zorder=0)
        ax.set_xlabel("macro-F1, 95% bootstrap interval")
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Reading the translation costs the per-language model nothing", x=0.01, ha="left",
                 fontsize=19, fontweight="bold")
    fig.text(0.01, -0.03, "Per-language XLM-R, out-of-fold predictions: 2,576 Czech and 2,600 Slovenian sentences. "
             "Above the line: one model trained on originals reads all three texts.", fontsize=12, color=TEXT2)
    fig.tight_layout()
    save(fig, "slide_accuracy.png")


# 3. Label-change matrices ---------------------------------------------------------------------------------------
def label_changes(report: bool = False):
    """report=True: the same matrices for report Section 6.1 (no slide headline or footnote)."""
    m = pd.read_csv(MET / "classification_change_matrix.csv")
    labels = ["Negative", "Neutral", "Positive"]
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    mats = {}
    for lang in ["CZ", "SL"]:
        d = m[(m.experiment == f"xlmr-{lang.lower()}") & (m.variant == "mt-madlad3b") & (m.compared_to == f"xlmr-{lang.lower()}:orig")]
        mats[lang] = d.pivot(index="label_a", columns="label_b", values="count").loc[labels, labels].to_numpy()
    vmax = max((M * (1 - np.eye(3))).max() for M in mats.values())
    for ax, (lang, title) in zip(axes, [("CZ", "Czech"), ("SL", "Slovenian")]):
        M = mats[lang]
        for i in range(3):
            for j in range(3):
                if i == j:   # unchanged: neutral grey, so colour shows only the changes
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#efefef", ec="white", lw=3))
                    ax.text(j, i, f"{M[i, j]:,}\nunchanged", ha="center", va="center", fontsize=13, color=TEXT2)
                else:
                    c = cmap(M[i, j] / vmax)
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color=c, ec="white", lw=3))
                    dark = M[i, j] / vmax > 0.55
                    ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=17, fontweight="bold",
                            color="white" if dark else TEXT)
        into = M[[0, 2], 1].sum()
        out = M[1, [0, 2]].sum()
        ax.set_xlim(-.5, 2.5); ax.set_ylim(2.5, -.5)
        ax.set_xticks(range(3), labels); ax.set_yticks(range(3), labels)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("label on the MADLAD translation", color=TEXT2)
        ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
        ax.set_title(f"{title}: {into} into Neutral, {out} out of it", fontsize=16, pad=48)
    axes[0].set_ylabel("label on the original", color=TEXT2)
    if report:
        fig.tight_layout()
        save(fig, "label_changes.png")
        return
    fig.suptitle("Labels change on 17–18% of sentences; only Czech drifts towards Neutral", x=0.01, ha="left",
                 fontsize=19, fontweight="bold", y=1.04)
    fig.text(0.01, -0.02, "Per-language XLM-R trained on originals, same model on both texts. "
             "Darker blue = more sentences changed that way.", fontsize=12, color=TEXT2)
    fig.tight_layout()
    save(fig, "slide_label_changes.png")


# 4. Translate-train vs originals across representations ---------------------------------------------------------
def robustness():
    sw = pd.read_csv(MET / "sparse_weighting.csv")
    st = pd.read_csv(MET / "static_aligned.csv")
    cp = pd.read_csv(MET / "classification_pairs.csv")
    reps = [("Binary BoW", lambda l: pair(sw, "sparse_lr-tt-madlad3b/binary", l, "mt-madlad3b", "sparse_lr/binary:orig")),
            ("Term frequency", lambda l: pair(sw, "sparse_lr-tt-madlad3b/tf", l, "mt-madlad3b", "sparse_lr/tf:orig")),
            ("TF-IDF", lambda l: pair(sw, "sparse_lr-tt-madlad3b/tfidf", l, "mt-madlad3b", "sparse_lr/tfidf:orig")),
            ("Static (fastText)", lambda l: pair(st, f"{l}-tt/per_text", l, "mt-madlad3b", f"{l}/per_text:orig")),
            ("XLM-R", lambda l: pair(cp, f"xlmr-tt-madlad3b-{l.lower()}", l, "mt-madlad3b", f"xlmr-{l.lower()}:orig"))]
    sn = pd.read_csv(MET / "seed_noise.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    n_gain = n_loss = n_gain2 = n_xlmr_gain = 0
    for ax, (lang, title) in zip(axes, [("CZ", "Czech"), ("SL", "Slovenian")]):
        for i, (name, f) in enumerate(reps):
            v, lo, hi = f(lang)
            sig = lo > 0 or hi < 0
            n_gain += lo > 0; n_loss += hi < 0
            if name == "XLM-R":
                n_xlmr_gain += lo > 0
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=ORIG, mfc=ORIG if sig else "white",
                        ms=11, mew=2, elinewidth=2.5, capsize=0, zorder=3)
            ax.text(hi + 0.004, i, f"{v:+.3f}".replace("-", "\u2212"), va="center", fontsize=14, color=TEXT)
        # XLM-R is the only representation with training noise: its second run (seed 100), from src/seed_noise.py
        r2 = sn[(sn["lang"] == lang) & (sn["comparison"] == "translate_train") & (sn["a"] == "seed100")].iloc[0]
        v, lo, hi = r2["value"], r2["ci_low"], r2["ci_high"]
        sig = lo > 0 or hi < 0
        n_gain2 += lo > 0
        y2 = len(reps) - 1 + 0.38
        ax.errorbar(v, y2, xerr=[[v - lo], [hi - v]], fmt="D", color=ORIG, mfc=ORIG if sig else "white",
                    ms=8, mew=2, elinewidth=1.5, capsize=0, zorder=3)
        ax.text(hi + 0.004, y2, f"{v:+.3f}".replace("-", "\u2212") + " 2nd run", va="center", fontsize=11,
                color=TEXT2)
        ax.axvline(0, color=TEXT2, lw=1.2, zorder=1)
        ax.set_title(title, fontsize=17)
        ax.set_xlim(-0.06, 0.11)
        ax.set_xticks([-0.05, 0, 0.05, 0.10], ["\u22120.05", "0", "+0.05", "+0.10"])
        ax.xaxis.grid(True, color=GRID, zorder=0)
        ax.set_xlabel("difference in macro-F1")
    axes[0].set_yticks(range(len(reps)), [r[0] for r in reps])
    axes[0].invert_yaxis()
    lo_gain = n_gain - (n_xlmr_gain - n_gain2)
    loss_text = "no significant losses" if n_loss == 0 else f"{n_loss} significant losses"
    gain_text = f"{lo_gain}\u2013{n_gain}" if lo_gain != n_gain else f"{n_gain}"
    fig.suptitle(f"Across five representations: {loss_text}, {gain_text} gains out of 10", x=0.01, ha="left",
                 fontsize=19, fontweight="bold")
    fig.text(0.01, -0.08, "Model trained and tested on MADLAD English minus model trained and tested on the originals; "
             "same sentences and labels.\nFilled: 95% paired-bootstrap interval excludes zero. Diamond: against a "
             "second training run of the XLM-R model on the originals (the other representations have no training noise).",
             fontsize=12, color=TEXT2)
    fig.tight_layout()
    save(fig, "slide_robustness.png")


# 5. Pooled vs per-language model on Slovenian ------------------------------------------------------------------
def pooled_trap():
    s = pd.read_csv(MET / "classification_scores.csv")
    models = [("Per-language model", "xlmr-sl", PERLANG), ("Pooled multilingual model", "xlmr", POOLED)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))
    for ax, (metric, ylabel, fmt) in zip(axes, [("macro_f1", "macro-F1", "{:.3f}"),
                                                 ("pred_share_neutral", "share of sentences labelled Neutral", "{:.0%}")]):
        for name, exp, c in models:
            ys = [score(s, exp, "SL", v, metric)[0] for v in ("orig", "mt-madlad3b")]
            ax.plot([0, 1], ys, "-o", color=c, lw=2.5, ms=10, mec="white", mew=1.5, zorder=3)
            ax.text(-0.06, ys[0], fmt.format(ys[0]), ha="right", va="center", fontsize=14, color=TEXT)
            label = f"{fmt.format(ys[1])}  {name}" if metric == "pred_share_neutral" else fmt.format(ys[1])
            ax.text(1.06, ys[1], label, ha="left", va="center", fontsize=14, color=TEXT)
        if metric == "pred_share_neutral":
            g = score(s, "xlmr-sl", "SL", "orig", "gold_share_neutral")[0]
            ax.axhline(g, color=TEXT2, ls=(0, (4, 3)), lw=1.2)
            ax.text(2.05, g, f"gold label: {g:.0%}", ha="right", va="bottom", fontsize=12, color=TEXT2)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xticks([0, 1], ["Slovenian\noriginal", "MADLAD\ntranslation"])
        ax.set_xlim(-0.5, 2.4 if metric == "pred_share_neutral" else 1.5)
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True, color=GRID, zorder=0)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    fig.suptitle("The pooled model's Slovenian loss comes from English labelling habits", x=0.01, ha="left",
                 fontsize=19, fontweight="bold")
    fig.text(0.01, -0.04, "XLM-R on Slovenian. The pooled model is trained on all five ParlaSent subsets; on the "
             "translation it applies the label mix of the English it trained on.", fontsize=12, color=TEXT2)
    fig.tight_layout()
    save(fig, "slide_pooled_trap.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mt_errors()
    accuracy()
    label_changes()
    label_changes(report=True)
    robustness()
    pooled_trap()
