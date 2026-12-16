"""Macro-F1, Cohen's kappa, label-change matrix, McNemar, bootstrap CIs.

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  results/predictions/, parlasent.parquet
Writes: results/metrics/classification_*.csv

Every number in report Section 6.1 comes from these files (WORKPLAN §3: notebooks and the report read only
results/metrics/). Everything is computed on the out-of-fold predictions: one label per sentence and text variant.

Outputs (tidy rows: experiment, lang, variant, [compared_to,] metric, value, ci_low, ci_high)
  classification_scores.csv         per prediction file, language and variant:
                                    n, macro_f1 and accuracy [95% bootstrap CI], f1 per class,
                                    share of each predicted label and of each gold label
  classification_pairs.csv          two label sets for the same sentences, b against a (compared_to = "a"):
                                    delta_macro_f1 = F1(b) - F1(a) [paired bootstrap CI], changed (share of
                                    sentences whose label differs), kappa [CI], only_a_right / only_b_right
                                    (McNemar's discordant pairs) and mcnemar_p (exact)
  classification_change_matrix.csv  label on a (rows) x label on b (columns), counts, for every pair
  classification_ablation.csv       macro_f1 [CI] of every preprocessing variant of the sparse models

Which pairs:
  * within each file, every CZ/SL variant against the originals (config reference_variant). For XLM-R this is
    the same model reading both texts (H1). For sparse_lr it is the CZ (SL) model on the originals against the
    EN model on the translations: two models, so a label change there mixes translation and model (D05, D25).
  * the cross-file comparisons listed in configs/metrics.yaml (translate-train, MT system, baseline vs XLM-R).

The bootstrap resamples test sentences with replacement, the same rows on both sides of a pair
(stats.bootstrap_ci). It covers which sentences were drawn, not training noise (one seed per fold).
"""
from __future__ import annotations

import numpy as np

from src.common import LABELS as _COMMON_LABELS, Paths, load_config, save_config

N_CLASSES = 3
LABELS = list(_COMMON_LABELS)  # Negative, Neutral, Positive (ids 0, 1, 2)


# --------------------------------------------------------------------------------------------------
# Fast metrics on integer labels 0..2 (the bootstrap calls these thousands of times)
# --------------------------------------------------------------------------------------------------

def confusion(y_true, y_pred) -> np.ndarray:
    return np.bincount(np.asarray(y_true) * N_CLASSES + np.asarray(y_pred),
                       minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)


def f1_per_class(y_true, y_pred) -> np.ndarray:
    cm = confusion(y_true, y_pred)
    denom = cm.sum(0) + cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, 2 * np.diag(cm) / denom, np.nan)


def macro_f1(y_true, y_pred) -> float:
    """Same as sklearn f1_score(average="macro"): mean over the classes present in gold or predictions."""
    return float(np.nanmean(f1_per_class(y_true, y_pred)))


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def kappa(a, b) -> float:
    """Cohen's kappa between two label sets (same as sklearn cohen_kappa_score)."""
    cm = confusion(a, b).astype(float)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


# --------------------------------------------------------------------------------------------------

def load_predictions(paths: Paths, name: str, gold: dict):
    import pandas as pd

    path = paths.predictions(name)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["gold"] = df["uid"].map(gold)
    if df["gold"].isna().any():
        raise RuntimeError(f"{path}: {df['gold'].isna().sum()} uids are not in parlasent.parquet")
    df["gold"] = df["gold"].astype(int)
    if df.duplicated(["uid", "variant"]).any():
        raise RuntimeError(f"{path}: a (uid, variant) appears twice")
    return df


def score_rows(name, lang, variant, d, boot) -> list[dict]:
    from src.stats import bootstrap_ci

    y, p = d["gold"].to_numpy(), d["pred"].to_numpy()
    base = {"experiment": name, "lang": lang, "variant": variant}
    rows = [{**base, "metric": "n", "value": len(d)}]
    for metric, fn in (("macro_f1", macro_f1), ("accuracy", accuracy)):
        v, lo, hi = bootstrap_ci(fn, y, p, **boot)
        rows.append({**base, "metric": metric, "value": v, "ci_low": lo, "ci_high": hi})
    for label, f1 in zip(LABELS, f1_per_class(y, p)):
        rows.append({**base, "metric": f"f1_{label.lower()}", "value": f1})
    for label, share in zip(LABELS, np.bincount(p, minlength=N_CLASSES) / len(p)):
        rows.append({**base, "metric": f"pred_share_{label.lower()}", "value": share})
    for label, share in zip(LABELS, np.bincount(y, minlength=N_CLASSES) / len(y)):
        rows.append({**base, "metric": f"gold_share_{label.lower()}", "value": share})
    return rows


def pair_rows(a_name, a_variant, b_name, b_variant, lang, da, db, boot):
    """Compare two label sets on the sentences both have. Returns (tidy rows, change-matrix rows)."""
    from src.stats import bootstrap_ci, discordant_counts, mcnemar_paired, paired_bootstrap_diff

    m = da[["uid", "gold", "pred"]].merge(db[["uid", "pred"]], on="uid", suffixes=("_a", "_b"))
    if len(m) != len(da) or len(m) != len(db):
        print(f"    note: {a_name}:{a_variant} vs {b_name}:{b_variant} ({lang}) share {len(m)} of "
              f"{len(da)} / {len(db)} sentences; compared on the shared ones")
    y, pa, pb = m["gold"].to_numpy(), m["pred_a"].to_numpy(), m["pred_b"].to_numpy()
    base = {"experiment": b_name, "lang": lang, "variant": b_variant, "compared_to": f"{a_name}:{a_variant}"}
    rows = [{**base, "metric": "n", "value": len(m)}]
    d, lo, hi = paired_bootstrap_diff(macro_f1, y, pa, pb, **boot)
    rows.append({**base, "metric": "delta_macro_f1", "value": d, "ci_low": lo, "ci_high": hi})
    rows.append({**base, "metric": "changed", "value": float(np.mean(pa != pb))})
    k, lo, hi = bootstrap_ci(kappa, pa, pb, **boot)
    rows.append({**base, "metric": "kappa", "value": k, "ci_low": lo, "ci_high": hi})
    only_a, only_b = discordant_counts(pa == y, pb == y)
    rows.append({**base, "metric": "only_a_right", "value": only_a})
    rows.append({**base, "metric": "only_b_right", "value": only_b})
    rows.append({**base, "metric": "mcnemar_p", "value": mcnemar_paired(pa == y, pb == y)[1]})
    cm = confusion(pa, pb)
    matrix = [{**base, "label_a": LABELS[i], "label_b": LABELS[j], "count": int(cm[i, j])}
              for i in range(N_CLASSES) for j in range(N_CLASSES)]
    return rows, matrix


def main(config_path: str, smoke: bool = False) -> None:
    import time

    import pandas as pd

    from src.common import LABEL2ID

    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)["classification"]
    boot = dict(cfg["bootstrap"])
    if smoke:
        boot["n_boot"] = 50
    ref = cfg["reference_variant"]
    t0 = time.perf_counter()

    table = pd.read_parquet(paths.table)
    gold = {u: int(l) if not isinstance(l, str) else LABEL2ID[l] for u, l in zip(table["uid"], table["label"])}

    preds = {}
    for name in cfg["experiments"]:
        df = load_predictions(paths, name, gold)
        if df is None:
            print(f"  skip {name}: {paths.predictions(name)} not found")
            continue
        preds[name] = df

    scores, pairs, matrices, ablation = [], [], [], []
    for name, df in preds.items():
        for (lang, variant), d in df.groupby(["lang", "variant"]):
            scores += score_rows(name, lang, variant, d, boot)
        for lang, dl in df.groupby("lang"):
            by_variant = dict(tuple(dl.groupby("variant")))
            if ref not in by_variant:
                continue
            for variant, d in by_variant.items():
                if variant != ref:
                    r, mtx = pair_rows(name, ref, name, variant, lang, by_variant[ref], d, boot)
                    pairs += r
                    matrices += mtx
        print(f"  {name}: {len(df)} predictions", flush=True)

    for comp in cfg.get("comparisons", []):
        (a_name, a_variant), (b_name, b_variant) = comp["a"].split(":"), comp["b"].split(":")
        if a_name not in preds or b_name not in preds:
            print(f"  skip comparison {comp['a']} -> {comp['b']}: prediction file missing")
            continue
        da = preds[a_name][preds[a_name]["variant"] == a_variant]
        db = preds[b_name][preds[b_name]["variant"] == b_variant]
        for lang in sorted(set(da["lang"]) & set(db["lang"])):
            r, mtx = pair_rows(a_name, a_variant, b_name, b_variant, lang,
                               da[da["lang"] == lang], db[db["lang"] == lang], boot)
            pairs += r
            matrices += mtx

    for name in cfg.get("ablation", []):
        path = paths.predictions(name).parent / f"{name}_ablation.csv"
        if not path.exists():
            print(f"  skip ablation {name}: {path} not found")
            continue
        df = pd.read_csv(path)
        df["gold"] = df["uid"].map(gold).astype(int)
        for (prep, lang, variant), d in df.groupby(["prep", "lang", "variant"]):
            from src.stats import bootstrap_ci

            v, lo, hi = bootstrap_ci(macro_f1, d["gold"].to_numpy(), d["pred"].to_numpy(), **boot)
            ablation.append({"experiment": name, "prep": prep, "lang": lang, "variant": variant,
                             "metric": "macro_f1", "value": v, "ci_low": lo, "ci_high": hi})

    out = {
        "classification_scores": pd.DataFrame(scores),
        "classification_pairs": pd.DataFrame(pairs),
        "classification_change_matrix": pd.DataFrame(matrices),
        "classification_ablation": pd.DataFrame(ablation),
    }
    paths.metrics("x").parent.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        for col in ("value", "ci_low", "ci_high"):
            if col in df:
                df[col] = df[col].astype(float).round(6)
        df.to_csv(paths.metrics(name), index=False)
        print(f"wrote {paths.metrics(name)} ({len(df)} rows)")
    save_config({"classification": cfg}, paths.metrics("x").parent, "classification_config.yaml")

    # short summary on screen; the report tables are built from the CSVs
    s = out["classification_scores"]
    f1 = s[s["metric"] == "macro_f1"].pivot_table(index=["experiment", "variant"], columns="lang", values="value")
    print("\nmacro-F1\n" + f1.round(3).to_string())
    p = out["classification_pairs"]
    if len(p):
        keep = p[p["metric"].isin(["delta_macro_f1", "changed", "kappa", "mcnemar_p"])]
        wide = keep.pivot_table(index=["experiment", "lang", "variant", "compared_to"], columns="metric",
                                values="value").round(3)
        print("\npairs (b = experiment:variant, a = compared_to)\n" + wide.to_string())
    print(f"\nmetrics_classification: done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
