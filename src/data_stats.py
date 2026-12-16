"""Descriptive statistics of the data for report Section 3 (Table 1 and the length comparison in 3.4).

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet, data/folds/assignments.csv, data/translations/<system>/<lang>.jsonl
Writes: results/metrics/data_subsets.csv, results/metrics/data_lengths.csv

data_subsets.csv  per subset (main = the 2,600 sentences of the official train/dev/test, addtest = the additional random
                  test sets): n, n_note_only (dropped), share of each label, and for the main subsets the agreement of
                  the two annotators on the three-way label (raw share and Cohen's kappa). The six-level annotations are
                  mapped to three labels as in ParlaSent: Negative and M_Negative -> Negative, N_Neutral and P_Neutral ->
                  Neutral, M_Positive and Positive -> Positive.
data_lengths.csv  per evaluated text set (CZ/SL originals, their translations by each MT system, native EN): median and
                  mean length in whitespace words, and the median ratio translation / original.
"""
from __future__ import annotations

from src.common import Paths, load_config


def three_way(label6):
    if label6 is None or label6 != label6 or str(label6) in ("None", ""):
        return None
    s = str(label6)
    if s.endswith("Negative"):
        return "Negative"
    if s.endswith("Positive"):
        return "Positive"
    return "Neutral"


def main(config_path: str, smoke: bool = False) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import cohen_kappa_score

    from src.common import LABELS

    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    load_config(config_path)  # configs/data.yaml; kept for the common stage interface
    table = pd.read_parquet(paths.table)
    table["subset"] = np.where(table["orig_split"] == "addtest", "addtest", "main")

    rows = []
    for (lang, subset), g in table.groupby(["lang", "subset"]):
        kept = g[~g["note_only"]]
        row = {"lang": lang, "subset": subset, "n": len(kept), "n_note_only": int(g["note_only"].sum())}
        labels = kept["label"].map(lambda l: LABELS[int(l)] if not isinstance(l, str) else l)
        for lab in LABELS:
            row[f"share_{lab.lower()}"] = round(float(np.mean(labels == lab)), 4)
            row[f"n_{lab.lower()}"] = int(np.sum(labels == lab))
        a1, a2 = kept["annotator1"].map(three_way), kept["annotator2"].map(three_way)
        both = a1.notna() & a2.notna()
        if both.sum() > 0:
            row["annotators_agree"] = round(float(np.mean(a1[both] == a2[both])), 4)
            row["annotators_kappa"] = round(float(cohen_kappa_score(a1[both], a2[both])), 4)
        rows.append(row)
    subsets = pd.DataFrame(rows)

    folds = pd.read_csv(paths.folds)
    evaluated = set(folds.loc[folds["role"] == "test", "uid"])
    ev = table[table["uid"].isin(evaluated) & ~table["note_only"]].set_index("uid")
    rows = []
    for lang, g in ev.groupby("lang"):
        words = g["sentence"].str.split().str.len()
        rows.append({"lang": lang, "variant": "orig" if lang != "EN" else "native", "n": len(g),
                     "median_words": float(words.median()), "mean_words": round(float(words.mean()), 2)})
        for system in ("madlad3b", "nllb600m"):
            path = paths.translations(system, lang)
            if lang == "EN" or not path.exists():
                continue
            mt = pd.read_json(path, lines=True).set_index("uid")["mt_text"].reindex(g.index).dropna()
            mt_words = mt.str.split().str.len()
            rows.append({"lang": lang, "variant": f"mt-{system}", "n": len(mt),
                         "median_words": float(mt_words.median()), "mean_words": round(float(mt_words.mean()), 2),
                         "median_ratio_to_orig": round(float((mt_words / words.reindex(mt.index)).median()), 3)})
    lengths = pd.DataFrame(rows)

    paths.metrics("x").parent.mkdir(parents=True, exist_ok=True)
    subsets.to_csv(paths.metrics("data_subsets"), index=False)
    lengths.to_csv(paths.metrics("data_lengths"), index=False)
    print(subsets.to_string(index=False))
    print()
    print(lengths.to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
