"""Pair co-assignment, ARI, NMI vs gold, silhouette, seed stability.

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  results/clusters/, results/embeddings/, parlasent.parquet
Writes: results/metrics/clustering_*.csv

RQ2 / H3: does an original and its translation end up in the same place in representation space?

Metrics (PROJECT.md 3.3), for every space, algorithm, k and seed:
  nmi_gold        NMI between a clustering and the gold sentiment labels (separate fits; for joint fits, computed
                  on the originals' part and on the translations' part). How much the clusters follow sentiment.
  ari_orig_mt     ARI between the clustering of the originals and the clustering of their translations, same
                  sentences, same k and seed. Separate fits: works in every space, including TF-IDF, where the two
                  texts live in different spaces. Joint fits: the two halves of one clustering.
  coassign        share of (original, translation) pairs in the same cluster (joint fits only: LaBSE, XLM-R).
  coassign_chance the share expected if the translation's cluster were independent of its original's, given the
                  cluster sizes: sum over clusters of p_orig(c) * p_mt(c). coassign is only informative against it.
  coassign_kappa  (coassign - chance) / (1 - chance): 0 = chance, 1 = every pair together. Comparable across
                  spaces and k, unlike the raw share (fewer, bigger clusters keep more pairs together by chance).
  silhouette      cosine silhouette of the clustering in its own space (cluster separation; not about pairs).
                  HDBSCAN: computed on the clustered points only (noise left out).
  n_clusters, noise_share  (HDBSCAN: k is chosen by the algorithm; noise points (-1) count as one extra cluster for
                  NMI and ARI.) A clustering with fewer than 2 real clusters is degenerate: it gets n_clusters and
                  noise_share but no NMI, ARI or silhouette (an ARI of 1 between two all-noise clusterings means nothing).
  seed_stability  mean ARI between the clusterings of every pair of seeds (k-means only).

Also, without any clustering (k-free check of H3, joint spaces in config `retrieval_spaces`):
  pair_top1       share of originals whose nearest translation (cosine) is their own translation
  pair_median_rank  median rank of the own translation among all translations (1 = nearest)
  These go to clustering_runs.csv / clustering_scores.csv with algo "retrieval", k = 0, seed = 0.

Link with classification (config `label_change_link`, joint k-means fits of one space): of the pairs whose predicted
label changes after translation (prediction file of the model that made the space), how many are split between
clusters, against the pairs whose label stays the same:
  split_if_label_changed, split_if_label_same, split_share_label_changed (share of split pairs whose label changed)

Outputs
  clustering_runs.csv    one row per run: space, algo, lang, variant, fit, k, seed, fold, metric, value
  clustering_scores.csv  summary over folds and seeds: experiment (<space>_<algo>), lang, variant, fit, k, metric,
                         value (mean over the 5 folds x 5 seeds), ci_low / ci_high (lowest / highest run: a range,
                         not a CI). k-means runs within each fold (D27, cluster.py).

Caveat for the report (PROJECT.md 3.3): in the XLM-R space the vectors come from a sentiment classifier
(the pooled model, D21), so high NMI against gold there partly reproduces the classifier's own labels.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from src.common import LABEL2ID, Paths, load_config, save_config


def coassignment(c_orig, c_mt) -> tuple[float, float]:
    """(observed share of pairs in the same cluster, share expected by chance from the cluster sizes)."""
    c_orig, c_mt = np.asarray(c_orig), np.asarray(c_mt)
    observed = float(np.mean(c_orig == c_mt))
    labels = np.union1d(c_orig, c_mt)
    p_o = np.array([np.mean(c_orig == c) for c in labels])
    p_m = np.array([np.mean(c_mt == c) for c in labels])
    return observed, float(p_o @ p_m)


def load_embeddings(paths: Paths, space: str, lang: str, variant: str):
    path = paths.results / "embeddings" / space / f"{lang}_{variant}.npz"
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    from sklearn.preprocessing import normalize

    return dict(zip(d["uids"].astype(str), normalize(d["X"].astype(np.float32))))


def main(config_path: str, smoke: bool = False) -> None:
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)["clustering"]
    t0 = time.perf_counter()

    table = pd.read_parquet(paths.table)
    gold = {u: int(l) if not isinstance(l, str) else LABEL2ID[l] for u, l in zip(table["uid"], table["label"])}

    runs = []
    degenerate = set()  # (space, algo, fit, lang, variant, seed, fold) with fewer than 2 real clusters
    for space in cfg["spaces"]:
        emb_cache = {}

        def emb(lang, variant):
            if (lang, variant) not in emb_cache:
                emb_cache[(lang, variant)] = load_embeddings(paths, space, lang, variant)
            return emb_cache[(lang, variant)]

        for algo in cfg["algos"]:
            path = paths.clusters(space, algo)
            if not path.exists():
                continue
            df = pd.read_csv(path)
            if "fold" not in df:  # files written before per-fold clustering (D27)
                df["fold"] = -1
            df["gold"] = df["uid"].map(gold)
            base = {"space": space, "algo": algo}

            def add(lang, variant, fit, k, seed, metric, value, fold=-1):
                runs.append({**base, "lang": lang, "variant": variant, "fit": fit, "k": k, "seed": seed,
                             "fold": fold, "metric": metric, "value": float(value)})

            # one clustering = one (fit, lang, seed, fold[, k]); HDBSCAN finds its own k per set, so no k there
            group_keys = ["fit", "lang", "seed", "fold"] + (["k"] if algo == "kmeans" else [])
            for keys, g in df.groupby(group_keys):
                fit, lang, seed, fold = keys[0], keys[1], keys[2], keys[3]
                parts = dict(tuple(g.groupby("variant")))
                for variant, d in parts.items():
                    k = int(d["k"].iloc[0])
                    if algo == "hdbscan":
                        add(lang, variant, fit, k, seed, "n_clusters", k, fold)
                        add(lang, variant, fit, k, seed, "noise_share", np.mean(d["cluster"] == -1), fold)
                    if d.loc[d["cluster"] >= 0, "cluster"].nunique() < 2:  # all noise, or one cluster
                        degenerate.add((space, algo, fit, lang, variant, seed, fold))
                        print(f"    WARNING {space}_{algo} {lang} {variant} {fit} seed {seed}: fewer than 2 clusters "
                              "(degenerate); no NMI, ARI or silhouette")
                        continue
                    add(lang, variant, fit, k, seed, "nmi_gold", normalized_mutual_info_score(d["gold"], d["cluster"]),
                        fold)
                    if cfg.get("silhouette") and fit == "separate":
                        e = emb(lang, variant)
                        dc = d[d["cluster"] >= 0]  # HDBSCAN noise has no cluster to be cohesive with
                        if e is not None and dc["cluster"].nunique() > 1:
                            X = np.stack([e[u] for u in dc["uid"]])
                            add(lang, variant, fit, k, seed, "silhouette",
                                silhouette_score(X, dc["cluster"], metric="cosine"), fold)
                if fit.startswith("joint:"):
                    mt = fit.split(":", 1)[1]
                    own = [v for v in parts if v != mt][0]
                    m = parts[own][["uid", "cluster"]].merge(parts[mt][["uid", "cluster"]], on="uid",
                                                              suffixes=("_o", "_m"))
                    obs, chance = coassignment(m["cluster_o"], m["cluster_m"])
                    k = int(parts[mt]["k"].iloc[0])
                    add(lang, mt, fit, k, seed, "coassign", obs, fold)
                    add(lang, mt, fit, k, seed, "coassign_chance", chance, fold)
                    add(lang, mt, fit, k, seed, "coassign_kappa",
                        (obs - chance) / (1 - chance) if chance < 1 else np.nan, fold)
                    add(lang, mt, fit, k, seed, "ari_orig_mt", adjusted_rand_score(m["cluster_o"], m["cluster_m"]), fold)

            # separate fits: originals' clustering vs each translation's clustering (same k and seed)
            sep = df[df["fit"] == "separate"]
            own_variant = {"CZ": "orig", "SL": "orig"}
            for lang, own in own_variant.items():
                s = sep[sep["lang"] == lang]
                if s.empty:
                    continue
                o = s[s["variant"] == own]
                for mt in sorted(set(s["variant"]) - {own}):
                    t = s[s["variant"] == mt]
                    on = ["uid", "seed", "fold"] + (["k"] if algo == "kmeans" else [])
                    m = o.merge(t, on=on, suffixes=("_o", "_m"))
                    for keys, g in m.groupby(on[1:]):
                        seed, fold = keys[0], keys[1]
                        if {(space, algo, "separate", lang, own, seed, fold),
                                (space, algo, "separate", lang, mt, seed, fold)} & degenerate:
                            continue
                        k = int(g["k"].iloc[0]) if algo == "kmeans" else int(g["k_m"].iloc[0])
                        add(lang, mt, "separate", k, seed, "ari_orig_mt",
                            adjusted_rand_score(g["cluster_o"], g["cluster_m"]), fold)

            # seed stability: mean ARI over pairs of seeds, same fit and set (k-means: and same k; HDBSCAN: the
            # seeds are UMAP's, and each seed may find a different number of clusters, reported under k = 0)
            if algo in ("kmeans", "hdbscan"):
                keys = ["fit", "lang", "variant"] + (["k"] if algo == "kmeans" else []) + ["fold"]
                for key, g in df.groupby(keys):
                    fit, lang, variant, fold = key[0], key[1], key[2], key[-1]
                    k = key[3] if algo == "kmeans" else 0
                    by_seed = {s: d.sort_values("uid")["cluster"].to_numpy() for s, d in g.groupby("seed")}
                    pairs = list(itertools.combinations(sorted(by_seed), 2))
                    if pairs:
                        add(lang, variant, fit, k, -1, "seed_stability",
                            np.mean([adjusted_rand_score(by_seed[a], by_seed[b]) for a, b in pairs]), fold)
            print(f"  {space}_{algo}: {len(df)} assignments  ({time.perf_counter() - t0:.0f}s)", flush=True)

    link = cfg.get("label_change_link")
    if link and paths.clusters(link["space"], "kmeans").exists() and paths.predictions(link["predictions"]).exists():
        c = pd.read_csv(paths.clusters(link["space"], "kmeans"))
        if "fold" not in c:
            c["fold"] = -1
        pr = pd.read_csv(paths.predictions(link["predictions"])).set_index(["uid", "variant"])["pred"]
        for (fit, lang, k, seed, fold), g in c[c["fit"].str.startswith("joint:")].groupby(
                ["fit", "lang", "k", "seed", "fold"]):
            mt = fit.split(":", 1)[1]
            o = g[g["variant"] != mt].set_index("uid")["cluster"]
            t = g[g["variant"] == mt].set_index("uid")["cluster"].reindex(o.index)
            own = g.loc[g["variant"] != mt, "variant"].iloc[0]
            changed = np.array([pr.get((u, own)) != pr.get((u, mt)) for u in o.index])
            split = (o != t).to_numpy()
            base = {"space": link["space"], "algo": "kmeans", "lang": lang, "variant": mt, "fit": fit, "k": k,
                    "seed": seed, "fold": fold}
            runs.append({**base, "metric": "split_if_label_changed", "value": float(split[changed].mean())})
            runs.append({**base, "metric": "split_if_label_same", "value": float(split[~changed].mean())})
            runs.append({**base, "metric": "split_share_label_changed", "value": float(changed[split].mean())})
        print(f"  label-change link: {link['space']} clusters vs {link['predictions']} predictions", flush=True)

    folds_df = pd.read_csv(paths.folds)
    fold_of = folds_df[folds_df["role"] == "test"].set_index("uid")["fold"]
    for space in cfg.get("retrieval_spaces", []):
        for lang in ("CZ", "SL"):
            orig = load_embeddings(paths, space, lang, "orig")
            if orig is None:
                continue
            for mt in sorted(p.stem.split("_", 1)[1] for p in (paths.results / "embeddings" / space).glob(f"{lang}_mt-*.npz")):
                trans = load_embeddings(paths, space, lang, mt)
                uids = np.array(sorted(set(orig) & set(trans)))
                # candidates: the translations of the same fold (D27), so XLM-R vectors from different fold models
                # are never compared; for LaBSE (one model) this only makes the candidate set smaller
                groups = (fold_of.reindex(uids).to_numpy() if cfg.get("retrieval_within_fold") and fold_of is not None
                          else np.zeros(len(uids), dtype=int))
                rank = np.empty(len(uids), dtype=int)
                for gval in np.unique(groups):
                    idx = np.where(groups == gval)[0]
                    A = np.stack([orig[u] for u in uids[idx]])
                    B = np.stack([trans[u] for u in uids[idx]])
                    sim = A @ B.T  # cosine: rows are L2-normalised
                    rank[idx] = 1 + (sim > np.diag(sim)[:, None]).sum(1)  # rank of the own translation
                base = {"space": space, "algo": "retrieval", "lang": lang, "variant": mt, "fit": "joint:" + mt,
                        "k": 0, "seed": 0, "fold": -1}
                runs.append({**base, "metric": "pair_top1", "value": float(np.mean(rank == 1))})
                runs.append({**base, "metric": "pair_median_rank", "value": float(np.median(rank))})
                print(f"  {space} retrieval {lang} {mt}: own translation nearest for {np.mean(rank == 1):.1%}, "
                      f"median rank {np.median(rank):.0f} of about {len(uids) // len(np.unique(groups))}", flush=True)

    if not runs:
        raise RuntimeError("no cluster files found: run the cluster stage first")
    runs = pd.DataFrame(runs)
    # HDBSCAN finds its own number of clusters, which differs between UMAP seeds: its runs are summarised together
    # under k = 0 (the count itself is the metric n_clusters, with its range); runs keep the count found
    by_k = runs.assign(k=runs["k"].where(runs["algo"] != "hdbscan", 0))
    summary = (by_k.groupby(["space", "algo", "lang", "variant", "fit", "k", "metric"])["value"]
               .agg(value="mean", ci_low="min", ci_high="max").reset_index())
    summary.insert(0, "experiment", summary["space"] + "_" + summary["algo"])
    summary = summary.drop(columns=["space", "algo"])
    for df in (runs, summary):
        for col in ("value", "ci_low", "ci_high"):
            if col in df:
                df[col] = df[col].round(6)
    paths.metrics("x").parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(paths.metrics("clustering_runs"), index=False)
    summary.to_csv(paths.metrics("clustering_scores"), index=False)
    save_config({"clustering": cfg}, paths.metrics("x").parent, "clustering_config.yaml")
    print(f"wrote {paths.metrics('clustering_runs')} ({len(runs)} rows), "
          f"{paths.metrics('clustering_scores')} ({len(summary)} rows)")

    k = cfg.get("main_k", 3)
    show = summary[(summary["k"] == k) | (summary["experiment"].str.endswith("hdbscan"))]
    show = show[show["metric"].isin(["coassign", "coassign_chance", "coassign_kappa", "ari_orig_mt", "nmi_gold",
                                     "silhouette", "seed_stability", "n_clusters", "noise_share"])]
    kappa = summary[summary["metric"] == "coassign_kappa"].pivot_table(
        index=["experiment", "lang", "variant"], columns="k", values="value")
    retrieval = summary[summary["experiment"].str.endswith("retrieval")]
    wide = show.pivot_table(index=["experiment", "lang", "variant", "fit"], columns="metric", values="value")
    print(f"\nk-means k = {k} (mean over seeds) and HDBSCAN\n" + wide.round(3).to_string())
    if len(kappa):
        print("\nchance-corrected co-assignment by k (H3)\n" + kappa.round(2).to_string())
    if len(retrieval):
        print("\npair retrieval (no clustering)\n" + retrieval.pivot_table(
            index=["experiment", "lang", "variant"], columns="metric", values="value").round(3).to_string())
    print(f"\nmetrics_clustering: done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
