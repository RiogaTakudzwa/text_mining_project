"""Training noise of the per-language XLM-R models: how much changes when only the seed changes.

The H1 results (Section 6.1) compare one trained model reading an original and its translation. Every fold was
trained once, so the paired bootstrap covers which test sentences were drawn, not which training run we got. A
second run with another seed (configs/xlmr_seed100.yaml) gives the missing noise floor:

  - between runs, same text: how often two runs that differ only in the seed give a sentence different labels, and
    how far their macro-F1 differs. This is the noise floor for the 17-18% translation change rate.
  - within each run, original vs translation: the H1 comparisons (macro-F1 difference, change rate, the Czech
    drift into Neutral), repeated on the second run. If they hold on both runs, they are not an accident of one run.
  - overlap: are the sentences that change under translation the same ones that change between runs?
  - the two-run average (mean class probabilities), a less noisy model: its translation change rate.
  - translate-train (D25) against each run's originals: does its gain hold against either run?

Reads:  results/predictions/<run>.csv for each run in configs/seed_noise.yaml and the translate-train run,
        data/processed/parlasent.parquet
Writes: results/metrics/seed_noise.csv (tidy: lang, comparison, a, b, metric, value, ci_low, ci_high)

Run: python -m src.seed_noise --config configs/seed_noise.yaml   (or run_pipeline.py --only seed_noise)
"""
from __future__ import annotations

import time

import numpy as np

from src.common import Paths, load_config
from src.metrics_classification import kappa, load_predictions, macro_f1

NEUTRAL = 1


def changed(a, b) -> float:
    return float(np.mean(np.asarray(a) != np.asarray(b)))


def main(config_path: str, smoke: bool = False) -> None:
    import pandas as pd

    from src.common import LABEL2ID
    from src.stats import bootstrap_ci, paired_bootstrap_diff

    paths = Paths(smoke=smoke)
    cfg = load_config(config_path)
    boot = dict(cfg["bootstrap"])
    if smoke:
        boot["n_boot"] = 50
    t0 = time.perf_counter()
    table = pd.read_parquet(paths.table)
    gold = {u: int(l) if not isinstance(l, str) else LABEL2ID[l] for u, l in zip(table["uid"], table["label"])}
    orig, main_mt = cfg["original"], f"mt-{cfg['main_mt']}"
    variants = [orig] + [f"mt-{s}" for s in cfg["mt_systems"]]
    rows = []

    def add(lang, comparison, a, b, metric, value, low=np.nan, high=np.nan):
        rows.append({"lang": lang, "comparison": comparison, "a": a, "b": b, "metric": metric,
                     "value": round(float(value), 6), "ci_low": round(float(low), 6), "ci_high": round(float(high), 6)})

    for lang in cfg["langs"]:
        runs = {}
        for run, stem in cfg["runs"].items():
            df = load_predictions(paths, stem.format(lang=lang.lower()), gold)
            if df is None:
                raise FileNotFoundError(f"{paths.predictions(stem.format(lang=lang.lower()))}: train it first")
            runs[run] = df[df["lang"] == lang]
        names = list(runs)
        # one table per run: rows = sentences, columns = variants, in the same sentence order for every run
        uids = sorted(set.intersection(*(set(d.loc[d["variant"] == orig, "uid"]) for d in runs.values())))
        if smoke:  # smoke runs translate only a few sentences: keep those that have every text
            uids = sorted(set(uids).intersection(*(set(d.loc[d["variant"] == v, "uid"]) for d in runs.values() for v in variants)))
        y = np.array([gold[u] for u in uids])
        pred = {r: {v: d[d["variant"] == v].set_index("uid").loc[uids, "pred"].to_numpy() for v in variants}
                for r, d in runs.items()}
        proba = {r: {v: d[d["variant"] == v].set_index("uid").loc[uids, ["p_neg", "p_neu", "p_pos"]].to_numpy()
                     for v in variants} for r, d in runs.items()}
        print(f"{lang}: {len(uids)} sentences, runs {', '.join(names)}", flush=True)

        # 1. each run on each text: macro-F1 [CI]
        for r in names:
            for v in variants:
                point, low, high = bootstrap_ci(macro_f1, y, pred[r][v], **boot)
                add(lang, "score", r, v, "macro_f1", point, low, high)

        # 2. between runs, same text: the noise floor
        a, b = names[0], names[1]
        for v in variants:
            pa, pb = pred[a][v], pred[b][v]
            add(lang, "between_runs", a, b, f"changed_{v}", changed(pa, pb),
                *bootstrap_ci(changed, pa, pb, **boot)[1:])
            add(lang, "between_runs", a, b, f"kappa_{v}", kappa(pa, pb))
            d, low, high = paired_bootstrap_diff(macro_f1, y, pa, pb, **boot)
            add(lang, "between_runs", a, b, f"f1_diff_{v}", d, low, high)
            add(lang, "between_runs", a, b, f"neutral_share_diff_{v}", np.mean(pb == NEUTRAL) - np.mean(pa == NEUTRAL))

        # 3. within each run, original vs translation: the H1 comparisons
        for r in names:
            for v in variants[1:]:
                po, pt = pred[r][orig], pred[r][v]
                add(lang, "translation", r, v, "changed", changed(po, pt), *bootstrap_ci(changed, po, pt, **boot)[1:])
                add(lang, "translation", r, v, "kappa", kappa(po, pt))
                d, low, high = paired_bootstrap_diff(macro_f1, y, po, pt, **boot)
                add(lang, "translation", r, v, "f1_diff", d, low, high)
                add(lang, "translation", r, v, "into_neutral", np.sum((po != NEUTRAL) & (pt == NEUTRAL)))
                add(lang, "translation", r, v, "out_of_neutral", np.sum((po == NEUTRAL) & (pt != NEUTRAL)))

        # 4. overlap: do translation changes fall on the sentences that are unstable between runs?
        unstable = pred[a][orig] != pred[b][orig]
        tr_a = pred[a][orig] != pred[a][main_mt]
        tr_b = pred[b][orig] != pred[b][main_mt]
        add(lang, "overlap", a, main_mt, "unstable_if_translation_changed", unstable[tr_a].mean())
        add(lang, "overlap", a, main_mt, "unstable_if_translation_same", unstable[~tr_a].mean())
        add(lang, "overlap", a, b, "translation_changed_in_both_runs", np.mean(tr_a & tr_b))
        add(lang, "overlap", a, b, "translation_changed_in_either_run", np.mean(tr_a | tr_b))
        same_dir = (pred[a][main_mt] == pred[b][main_mt])[tr_a & tr_b]
        add(lang, "overlap", a, b, "same_new_label_if_changed_in_both", same_dir.mean() if len(same_dir) else np.nan)

        # 5. the two-run average: a less noisy model
        avg = {v: np.mean([proba[r][v] for r in names], axis=0).argmax(1) for v in variants}
        for v in variants[1:]:
            add(lang, "average", "+".join(names), v, "changed", changed(avg[orig], avg[v]),
                *bootstrap_ci(changed, avg[orig], avg[v], **boot)[1:])
            d, low, high = paired_bootstrap_diff(macro_f1, y, avg[orig], avg[v], **boot)
            add(lang, "average", "+".join(names), v, "f1_diff", d, low, high)
        for v in variants:
            add(lang, "average", "+".join(names), v, "macro_f1", macro_f1(y, avg[v]))

        # 6. translate-train (trained and tested on MADLAD English) minus each run on the originals
        stem = cfg["translate_train"].format(lang=lang.lower())
        tt = load_predictions(paths, stem, gold)
        if tt is None:
            raise FileNotFoundError(f"{paths.predictions(stem)}: train it first")
        tt = tt[(tt["lang"] == lang) & (tt["variant"] == main_mt)].set_index("uid").loc[uids, "pred"].to_numpy()
        for r in names:
            d, low, high = paired_bootstrap_diff(macro_f1, y, pred[r][orig], tt, **boot)
            add(lang, "translate_train", r, stem, "f1_diff", d, low, high)

    out = paths.metrics("seed_noise")
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    print(res.to_string(index=False))
    print(f"\nwrote {out} ({len(res)} rows) in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/seed_noise.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.config, args.smoke)
