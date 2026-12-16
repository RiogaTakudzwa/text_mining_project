"""Figures for report 4.4 and 6.2 (clustering): co-assignment by k, structure by k, dendrograms.

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  results/metrics/clustering_scores.csv, results/embeddings/<space>/ (dendrograms only)
Writes: results/figures/cl_coassign_by_k.png, cl_structure_by_k.png, cl_dendrograms.png

cl_coassign_by_k    H3: chance-corrected share of (original, translation) pairs in the same cluster, for each k,
                    LaBSE vs XLM-R (joint fits). Band = lowest to highest of the 5 seeds.
cl_structure_by_k   how much cluster structure each space has (silhouette) and how much of it is sentiment
                    (NMI with gold), originals only, separate fits. Answers "why k = 3?": no space shows a k
                    with clearly better separation, and only XLM-R's clusters follow sentiment.
cl_dendrograms      Ward dendrogram of the Czech originals in each space, top 30 merges. A large jump in merge
                    height near the top would mark a natural number of clusters.
"""
from __future__ import annotations

from src.common import Paths, load_config

# Default validated categorical slots 1-3 (dataviz reference palette), fixed per space, never by rank
COLORS = {"labse": "#257de0", "xlmr_oof": "#f47230", "tfidf_svd": "#00b894"}
NAMES = {"labse": "LaBSE", "xlmr_oof": "XLM-R (fine-tuned)", "tfidf_svd": "TF-IDF + SVD"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main(config_path: str, smoke: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    load_config(config_path)  # configs/metrics.yaml; kept for the common stage interface
    s = pd.read_csv(paths.metrics("clustering_scores"))
    out = paths.figures
    out.mkdir(parents=True, exist_ok=True)
    km = s[s["experiment"].str.endswith("_kmeans")].copy()
    km["space"] = km["experiment"].str.removesuffix("_kmeans")

    # 1. co-assignment by k --------------------------------------------------------------------------------
    co = km[km["metric"] == "coassign_kappa"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, lang, title in zip(axes, ("CZ", "SL"), ("Czech", "Slovenian")):
        for space in ("labse", "xlmr_oof"):
            for variant, ls, mk in (("mt-madlad3b", "-", "o"), ("mt-nllb600m", "--", "s")):
                d = co[(co["space"] == space) & (co["lang"] == lang) & (co["variant"] == variant)].sort_values("k")
                if d.empty:
                    continue
                x = np.arange(len(d))
                ax.fill_between(x, d["ci_low"], d["ci_high"], color=COLORS[space], alpha=0.12, linewidth=0)
                ax.plot(x, d["value"], ls, color=COLORS[space], linewidth=2, marker=mk, markersize=6,
                        label=f"{NAMES[space]}, {'MADLAD' if 'madlad' in variant else 'NLLB-600M'}")
                ax.set_xticks(x, [str(k) for k in d["k"]])
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("number of clusters k", color=INK_2, fontsize=9)
        ax.set_ylim(0, 1)
        style(ax)
    axes[0].set_ylabel("pairs in the same cluster\n(0 = chance, 1 = all)", color=INK_2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Original and translation in the same cluster, by k (k-means, joint fits; band = range over 5 seeds)",
                 color=INK, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out / "cl_coassign_by_k.png", dpi=200)
    plt.close(fig)

    # 2. structure by k --------------------------------------------------------------------------------------
    orig = km[(km["fit"] == "separate") & km["variant"].isin(["orig", "native"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric, ylabel in zip(axes, ("silhouette", "nmi_gold"),
                                  ("silhouette (cosine)", "NMI with gold sentiment")):
        for space in ("tfidf_svd", "labse", "xlmr_oof"):
            for lang, ls, mk in (("CZ", "-", "o"), ("SL", "--", "s"), ("EN", ":", "^")):
                d = orig[(orig["space"] == space) & (orig["lang"] == lang) & (orig["metric"] == metric)].sort_values("k")
                if d.empty:
                    continue
                x = np.arange(len(d))
                ax.plot(x, d["value"], ls, color=COLORS[space], linewidth=2, marker=mk, markersize=6,
                        label=f"{NAMES[space]}, {lang}")
                ax.set_xticks(x, [str(k) for k in d["k"]])
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
        ax.set_xlabel("number of clusters k", color=INK_2, fontsize=9)
        ax.set_ylim(bottom=0)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Cluster structure by k, originals (k-means, separate fits, mean over 5 seeds)",
                 color=INK, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    fig.savefig(out / "cl_structure_by_k.png", dpi=200)
    plt.close(fig)

    # 3. dendrograms -----------------------------------------------------------------------------------------
    from scipy.cluster.hierarchy import dendrogram, linkage

    spaces = [sp for sp in ("tfidf_svd", "labse", "xlmr_oof")
              if (paths.results / "embeddings" / sp / "CZ_orig.npz").exists()]
    if spaces:
        fig, axes = plt.subplots(1, len(spaces), figsize=(3.6 * len(spaces), 3.4), squeeze=False)
        for ax, sp in zip(axes[0], spaces):
            X = np.load(paths.results / "embeddings" / sp / "CZ_orig.npz", allow_pickle=True)["X"].astype(np.float64)
            norms = np.linalg.norm(X, axis=1)
            X = X[norms > 0] / norms[norms > 0, None]  # TF-IDF: a few sentences are empty after stop-word removal
            Z = linkage(X, method="ward")
            dendrogram(Z, ax=ax, truncate_mode="lastp", p=30, no_labels=True,
                       color_threshold=0, above_threshold_color=COLORS[sp])
            top = Z[-6:, 2][::-1]  # heights of the last merges: 2 clusters, 3, 4, ...
            ax.set_title(f"{NAMES[sp]}\nlast merges: " + ", ".join(f"{h:.1f}" for h in top[:4]),
                         color=INK, fontsize=9.5, loc="left")
            ax.set_ylabel("merge distance (Ward)", color=INK_2, fontsize=9)
            style(ax)
        fig.suptitle("Ward dendrograms of the Czech originals (top 30 merges)", color=INK, fontsize=10.5,
                     x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out / "cl_dendrograms.png", dpi=200)
        plt.close(fig)
    print(f"plot_clustering: wrote figures to {out} (dendrograms: {', '.join(spaces) or 'no embeddings found'})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
