"""Figure 2 of the report (Section 5.1): one fold of the cross-validation, drawn as a grid.

Rows are the subsets, columns the parts of the fold; the Czech and Slovenian test sentences also appear translated,
scored by the same model as their originals. Counts come from data/folds/assignments.csv (fold 0), so the figure
matches Table 5.1.

Usage: .venv/bin/python report/tools/fold_diagram.py   ->  results/figures/protocol_fold.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import Paths  # noqa: E402

# Same inks as the error-analysis and clustering figures. Grey shades only: blue and red mean
# Positive and Negative in the other figures, so they are kept out of a diagram about data splits.
INK, INK2, AXIS = "#191919", "#666666", "#c2c2c2"
TRAIN, DEV, TEST = "#e7e7e7", "#f7f7f7", "#4d4d4d"


def counts(paths: Paths, fold: int = 0) -> dict:
    folds = pd.read_csv(paths.folds)
    table = pd.read_parquet(paths.table).set_index("uid")
    f = folds[folds["fold"] == fold].join(table[["lang"]], on="uid")
    # The additional test sets (uid ...-addtest-...) are training rows of their language's subset; Table 5.1 and the
    # figure count them with Slovak and BCS, as data that is trained on and never evaluated.
    addtest = f["uid"].str.contains("-addtest-")
    other = ~f["lang"].isin(["CZ", "SL", "EN"]) | addtest
    n = f[~other].groupby(["lang", "role"]).size()
    rows = {lang: {role: int(n.get((lang, role), 0)) for role in ("train", "dev", "test")} for lang in ("CZ", "SL", "EN")}
    rows["other"] = {"train": int(other.sum())}
    assert set(f.loc[other, "role"]) == {"train"}, "a never-evaluated row is in a dev or test part"
    return rows


def cell(ax, x, y, w, h, text, fill, edge=AXIS, color=INK, lw=0.8, weight="normal", size=9.5):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size, weight=weight)


def bracket(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1, x1], [y + 0.12, y, y, y + 0.12], color=INK2, linewidth=0.9, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y - 0.14, text, ha="center", va="top", color=INK, fontsize=8.8, linespacing=1.35)


def main() -> None:
    paths = Paths()
    c = counts(paths)
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 200})

    # columns: x position and width
    col = {"train": (2.9, 2.0), "dev": (5.05, 1.2), "test": (6.4, 1.55), "mt": (8.95, 2.95)}
    h, rows = 0.7, [("CZ", "Czech"), ("SL", "Slovenian"), ("EN", "English"),
                     ("other", "Slovak, BCS,\nadditional test sets")]
    ys = {key: 3.85 - i * 0.95 for i, (key, _) in enumerate(rows)}

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(-0.75, 5.15)
    ax.axis("off")

    for name, label in (("train", "train"), ("dev", "dev"), ("test", "test"), ("mt", "test, machine-translated")):
        x, w = col[name]
        ax.text(x + w / 2, 5.02, label, ha="center", va="center", color=INK2, fontsize=9.5, weight="bold")
    ax.text(col["mt"][0] + col["mt"][1] / 2, 5.02 - 0.29, "by MADLAD-400 3B and by NLLB-600M", ha="center",
            va="center", color=INK2, fontsize=8.5)

    for key, label in rows:
        y = ys[key]
        ax.text(2.7, y + h / 2, label, ha="right", va="center", color=INK, fontsize=9.5, linespacing=1.25)
        r = c[key]
        cell(ax, *col["train"][:1], y, col["train"][1], h, f"{r['train']:,}", TRAIN)
        if key == "other":
            x0 = col["dev"][0]
            ax.text(x0 + 0.05, y + h / 2, "training data only, never evaluated", ha="left", va="center",
                    color=INK2, fontsize=9, style="italic")
            continue
        cell(ax, col["dev"][0], y, col["dev"][1], h, f"{r['dev']:,}", DEV)
        cell(ax, col["test"][0], y, col["test"][1], h, f"{r['test']:,}", TEST, edge=TEST, color="white",
             weight="bold")
        if key == "EN":
            ax.text(col["mt"][0] + 0.05, y + h / 2, "native English: the control,\nnot translated", ha="left",
                    va="center", color=INK2, fontsize=9, style="italic", linespacing=1.3)
            continue
        cell(ax, col["mt"][0], y, col["mt"][1], h, f"the same {r['test']:,} sentences\nin English", "white", edge=TEST,
             lw=1.6)
        x_from = col["test"][0] + col["test"][1]
        ax.add_patch(FancyArrowPatch((x_from + 0.08, y + h / 2), (col["mt"][0] - 0.08, y + h / 2),
                                     arrowstyle="-|>", mutation_scale=12, color=INK, linewidth=1.1))
        ax.text((x_from + col["mt"][0]) / 2, y + h / 2 + 0.1, "MT", ha="center", va="bottom", color=INK2,
                fontsize=8.5)

    y_br = ys["other"] - 0.22
    bracket(ax, col["train"][0], col["dev"][0] + col["dev"][1], y_br,
            "train this fold's models\n(dev: model selection only)\n"
            "per-language: own row\npooled XLM-R: all rows")
    bracket(ax, col["test"][0], col["mt"][0] + col["mt"][1], y_br,
            "scored by this fold's models, which saw neither\n"
            "XLM-R: one model reads both texts\n"
            "sparse: an English model reads the translation")

    ax.set_title("One fold of five (fold 0): every evaluated sentence is tested in exactly one fold",
                 loc="left", color=INK, fontsize=10.5, weight="bold", pad=4)
    out = paths.figures / "protocol_fold.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


if __name__ == "__main__":
    main()
