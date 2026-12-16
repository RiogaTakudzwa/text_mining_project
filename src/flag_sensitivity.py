"""Sensitivity check: the H1 comparisons with and without the flagged translations (DECISIONS D16).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  results/predictions/xlmr-{cz,sl}.csv, data/translations/<system>/qa.csv, parlasent.parquet
Writes: results/metrics/classification_flag_sensitivity.csv

Section 3.3 keeps translations with automatic failure flags (D16) and promises the main H1 comparison without them.
For each per-language XLM-R model trained on originals (D22), language and MT system, this compares the original
with the translation on all sentences and on the sentences whose translation by that system is not flagged:
delta macro-F1 [paired bootstrap CI], share of changed labels, kappa, McNemar.
"""
from __future__ import annotations

from src.common import LABEL2ID, Paths, load_config

MODELS = {"CZ": "xlmr-cz", "SL": "xlmr-sl"}
SYSTEMS = ["madlad3b", "nllb600m"]


def main(config_path: str, smoke: bool = False) -> None:
    import pandas as pd

    from src.metrics_classification import load_predictions, pair_rows

    paths = Paths(smoke=smoke)
    boot = dict(load_config(config_path)["classification"]["bootstrap"])
    if smoke:
        boot["n_boot"] = 50
    table = pd.read_parquet(paths.table)
    gold = {u: int(l) if not isinstance(l, str) else LABEL2ID[l] for u, l in zip(table["uid"], table["label"])}

    rows = []
    for lang, name in MODELS.items():
        pred = load_predictions(paths, name, gold)
        if pred is None:
            print(f"  {name}: no predictions, skipped")
            continue
        orig = pred[pred["variant"] == "orig"]
        for system in SYSTEMS:
            qa = pd.read_csv(paths.translations_dir(system) / "qa.csv")
            flagged = set(qa.loc[qa["flagged"].astype(bool), "uid"])
            mt = pred[pred["variant"] == f"mt-{system}"]
            for subset, keep in (("all", lambda d: d), ("unflagged", lambda d: d[~d["uid"].isin(flagged)])):
                r, _ = pair_rows(name, "orig", name, f"mt-{system}", lang, keep(orig), keep(mt), boot)
                rows += [{**x, "subset": subset, "n_flagged": len(flagged & set(orig["uid"]))} for x in r]
    out = pd.DataFrame(rows)
    path = paths.results / "metrics" / "classification_flag_sensitivity.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.5f")
    show = out[out["metric"].isin(["n", "delta_macro_f1", "changed", "kappa", "mcnemar_p"])]
    print(show.pivot_table(index=["lang", "variant", "subset"], columns="metric", values="value").round(4).to_string())
    print(f"-> {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/metrics.yaml (bootstrap settings)")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
