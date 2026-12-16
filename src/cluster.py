"""k-means / HDBSCAN over each representation space, several k and seeds.

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  results/embeddings/
Writes: results/clusters/<space>_<algo>.csv

Two kinds of fit (column `fit`):
  * separate  one clustering per (language, variant): the originals alone, each translation alone, native EN alone.
              Every space has these. metrics_clustering.py compares the clustering of the originals with the
              clustering of their translations (ARI) and each clustering with the gold labels (NMI).
  * joint:<mt variant>  (multilingual spaces only: LaBSE, XLM-R) one clustering of a language's originals and one
              system's translations together, e.g. CZ_orig + CZ_mt-madlad3b. Original and translation get cluster ids
              from the same model, so we can ask whether each pair lands in the same cluster (pair co-assignment, H3).

k-means on L2-normalised vectors (Euclidean distance on unit vectors ranks pairs as cosine does), k in the config
(k = 3 is the main setting, D07), several seeds for stability. HDBSCAN (D09) chooses the number of clusters itself and
labels outliers -1; it runs on the separate fits of the spaces listed in the config, after a UMAP reduction to a few
dimensions (config `hdbscan.umap`): on the raw 768-dimensional LaBSE vectors it found no structure at all.

`--hdbscan-only` reruns HDBSCAN without redoing k-means (which takes most of the time).

k-means runs within each fold (config `per_fold`, D27): the out-of-fold XLM-R vectors come from five different fold
models, each with its own geometry, so a clustering of all sentences at once partly recovers the folds instead of the
content (on Czech originals at k = 10, NMI with the fold 0.52 against 0.19 with gold). Within one fold every vector comes
from one model. The same is done in every space so that the spaces are compared on equal terms (about 515 originals and
515 translations per fold and language).

Output: results/clusters/<space>_kmeans.csv and <space>_hdbscan.csv with columns
    uid, lang, variant, fit, fold, k, seed, cluster
(WORKPLAN §3, plus `fit` and `fold`; fold = -1 when all sentences are clustered together, as HDBSCAN does;
HDBSCAN rows have k = number of clusters found and seed = the UMAP seed).
"""
from __future__ import annotations

import time

from src.common import Paths, load_config, save_config


def load_space(paths: Paths, space: str, lang: str, variant: str):
    import numpy as np

    path = paths.results / "embeddings" / space / f"{lang}_{variant}.npz"
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    from sklearn.preprocessing import normalize

    return d["uids"].astype(str), normalize(d["X"].astype(np.float32))


def run_kmeans(X, k: int, seed: int, n_init: int):
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X)


def reduce_umap(X, opts: dict, seed: int = 0):
    """UMAP to a few dimensions before HDBSCAN (fixed seed, so reruns give the same clusters)."""
    import umap

    return umap.UMAP(n_components=opts["n_components"], n_neighbors=opts["n_neighbors"],
                     min_dist=opts["min_dist"], metric=opts["metric"], random_state=seed,
                     compatibility_layout=True).fit_transform(X)


def main(config_path: str, smoke: bool = False, hdbscan_only: bool = False) -> None:
    import numpy as np
    import pandas as pd

    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)
    km = cfg["kmeans"]
    if smoke:
        km = dict(km, k=km["k"][:2], seeds=km["seeds"][:2], n_init=2)
    out_dir = paths.results / "clusters"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for space, opts in cfg["spaces"].items():
        sets = {}  # (lang, variant) -> (uids, X)
        for lang, own in cfg["originals"].items():
            variants = [own] + ([f"mt-{s}" for s in cfg["mt_systems"]] if lang in cfg["translated_langs"] else [])
            for v in variants:
                loaded = load_space(paths, space, lang, v)
                if loaded is not None:
                    sets[(lang, v)] = loaded
        if not sets:
            print(f"  skip {space}: no files in {paths.results / 'embeddings' / space}")
            continue

        fits = [(lang, v, "separate", [(lang, v)]) for lang, v in sets]
        if opts.get("joint"):
            for lang in cfg["translated_langs"]:
                own = cfg["originals"][lang]
                for s in cfg["mt_systems"]:
                    if (lang, own) in sets and (lang, f"mt-{s}") in sets:
                        fits.append((lang, f"mt-{s}", f"joint:mt-{s}", [(lang, own), (lang, f"mt-{s}")]))

        fold_of = None
        if cfg.get("per_fold"):
            folds = pd.read_csv(paths.folds)
            fold_of = folds[folds["role"] == "test"].set_index("uid")["fold"]

        rows = []
        for lang, _, fit, members in ([] if hdbscan_only else fits):
            X_all = np.vstack([sets[m][1] for m in members])
            uids_all = np.concatenate([sets[m][0] for m in members])
            variants_all = np.concatenate([[m[1]] * len(sets[m][0]) for m in members])
            fold_all = (fold_of.reindex(uids_all).to_numpy() if fold_of is not None
                        else np.full(len(uids_all), -1))
            for fold in sorted(set(fold_all)):
                sel = fold_all == fold
                X, uids, variants = X_all[sel], uids_all[sel], variants_all[sel]
                for k in km["k"]:
                    if k >= len(X):
                        continue
                    for seed in km["seeds"]:
                        labels = run_kmeans(X, k, seed, km["n_init"])
                        rows.append(pd.DataFrame({"uid": uids, "lang": lang, "variant": variants, "fit": fit,
                                                  "fold": int(fold), "k": k, "seed": seed, "cluster": labels}))
            print(f"  {space:9} {lang} {fit:18} {'+'.join(m[1] for m in members):24} n={len(X_all):5}"
                  f"{' in 5 folds' if fold_of is not None else ''}  ({time.perf_counter() - t0:.0f}s)", flush=True)
        if rows:
            df = pd.concat(rows, ignore_index=True)
            df.to_csv(paths.clusters(space, "kmeans"), index=False)
            print(f"wrote {paths.clusters(space, 'kmeans')} ({len(df)} rows)")

        hd = cfg.get("hdbscan", {})
        if space in hd.get("spaces", []):
            from sklearn.cluster import HDBSCAN

            # the UMAP reduction depends on its seed, so HDBSCAN runs once per seed (column `seed`); a config with
            # a single `seed` instead of `seeds` gives one run, as before
            umap_opts = hd.get("umap") or {}
            umap_seeds = umap_opts.get("seeds", [umap_opts.get("seed", 0)])
            if smoke:
                umap_seeds = umap_seeds[:2]
            rows = []
            for (lang, v), (uids, X) in sets.items():
                for useed in umap_seeds:
                    Z = reduce_umap(X, umap_opts, useed) if umap_opts else X
                    labels = HDBSCAN(min_cluster_size=hd["min_cluster_size"], min_samples=hd.get("min_samples"),
                                     copy=True).fit_predict(Z)
                    n_clusters = len(set(labels) - {-1})
                    rows.append(pd.DataFrame({"uid": uids, "lang": lang, "variant": v, "fit": "separate",
                                              "fold": -1, "k": n_clusters, "seed": useed, "cluster": labels}))
                    print(f"  {space:9} {lang} hdbscan {v:12} UMAP seed {useed}: {n_clusters} clusters, "
                          f"{np.mean(labels == -1):.0%} noise", flush=True)
            df = pd.concat(rows, ignore_index=True)
            df.to_csv(paths.clusters(space, "hdbscan"), index=False)
            print(f"wrote {paths.clusters(space, 'hdbscan')} ({len(df)} rows)")

    save_config(cfg, out_dir, "config.yaml")
    print(f"cluster: done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    parser.add_argument("--hdbscan-only", action="store_true", help="rerun HDBSCAN only, keep the k-means files")
    args = parser.parse_args()
    main(args.config, args.smoke, args.hdbscan_only)
