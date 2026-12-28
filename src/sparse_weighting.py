"""Binary BoW vs term frequency vs TF-IDF for the sparse classifier (DECISIONS D29).

Owner: Neural track (Takudzwa), for the classical track's baseline  (see docs/WORKPLAN.md)
Reads:  configs/sparse.yaml (through base_config), parlasent.parquet, assignments.csv, preprocessed cache
Writes: results/predictions/sparse_weighting.csv            weighting, model, uid, lang, variant, fold, pred, p_*
        results/predictions/sparse_weighting_selection.csv  dev macro-F1 of every combination tried
        results/metrics/sparse_weighting.csv                macro-F1 [CI] per weighting, and paired differences

The course brief lists binary BoW, term frequency and TF-IDF as the sparse representations. The baseline
(src/classify_sparse.py) uses TF-IDF only. This script reruns its setups, folds, preprocessing variants and
C/class_weight grid with each weighting, changing only the vectorizer's weighting settings (configs/sparse_weighting.yaml).
Model selection is the baseline's own (`run_setup`), so every weighting gets the same dev selection.

The TF-IDF run must reproduce the committed sparse_lr.csv and sparse_lr-tt-madlad3b.csv exactly (logistic regression
with lbfgs is deterministic); the script checks this, which shows the harness is the baseline's.

Metrics: per weighting, model, language and text variant, macro-F1 with a bootstrap CI; each weighting against TF-IDF
on the same sentences; and, within each weighting, the translate-train comparison of D25 (CZ/SL model on originals
vs the translate-train model on MADLAD English, same sentences and labels). Functions from metrics_classification.
"""
from __future__ import annotations

import os
import time

from src.common import LABEL2ID, Paths, ROOT, load_config, save_config


def fold_setups(f, cfg, available):
    """The baseline's setups for one fold, as in classify_sparse.main: (model, setup, train, dev, tests)."""
    mt_variants = [f"mt-{s}" for s in cfg["mt_systems"]]
    tt = cfg.get("translate_train", {})

    def rows(lang, role):
        return [u for u in f.loc[(f["lang"] == lang) & (f["role"] == role), "uid"]]

    setups = []
    for lang in cfg["langs"]:
        own = "native" if lang == "EN" else "orig"
        train = [(u, own) for u in rows(lang, "train") if (u, own) in available]
        dev = [(u, own) for u in rows(lang, "dev") if (u, own) in available]
        tests = [(u, lang, own) for u in rows(lang, "test")]
        if lang == "EN":
            tests += [(u, other, v) for other in cfg["langs"] if other != "EN"
                      for v in mt_variants for u in rows(other, "test")]
        setups.append((cfg["model_name"], lang, train, dev, tests))
        if tt.get("enabled") and lang != "EN":
            v_tt = f"mt-{tt['system']}"
            setups.append((tt["model_name"], f"{lang}-tt", [(u, v_tt) for u, _ in train],
                           [(u, v_tt) for u, _ in dev], [(u, lang, v) for v in mt_variants for u in rows(lang, "test")]))
    return setups


def run_job(weighting, overrides, fold, f, cfg, texts, gold, available, smoke):
    """All setups of one fold with one weighting. Returns (predictions, selection)."""
    import pandas as pd

    from src.classify_sparse import run_setup

    cfg = {**cfg, "features": {k: {**v, **overrides} for k, v in cfg["features"].items()}}
    preds, sels = [], []
    for model, setup, train, dev, tests in fold_setups(f, cfg, available):
        if smoke:
            tests = [t for t in tests if (t[0], t[2]) in available]
            # untranslated training rows keep their original text, as in classify_xlmr: too few translations for five folds
            train = [t if t in available else (t[0], "orig") for t in train]
            dev = [t if t in available else (t[0], "orig") for t in dev]
        t0 = time.perf_counter()
        best, _, sel = run_setup(setup, train, dev, tests, texts, gold, cfg, fold)
        preds.append(best.assign(weighting=weighting, model=model))
        sels.append(sel.assign(weighting=weighting, model=model))
        print(f"  {weighting:6} fold {fold} {setup:6} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return pd.concat(preds, ignore_index=True), pd.concat(sels, ignore_index=True)


def metrics(pred, gold, ref, boot):
    from src.metrics_classification import pair_rows, score_rows

    pred = pred.assign(gold=pred["uid"].map(gold).astype(int))
    rows = []
    groups = {k: d for k, d in pred.groupby(["weighting", "model", "lang", "variant"])}
    for (w, model, lang, variant), d in groups.items():
        rows += score_rows(f"{model}/{w}", lang, variant, d, boot)
        if w != ref and (ref, model, lang, variant) in groups:   # this weighting vs TF-IDF, same sentences
            r, _ = pair_rows(f"{model}/{ref}", variant, f"{model}/{w}", variant, lang,
                             groups[(ref, model, lang, variant)], d, boot)
            rows += r
    # D25 within each weighting: CZ/SL model on originals vs translate-train model on MADLAD English
    for (w, model, lang, variant), d in groups.items():
        if model.endswith("-tt-madlad3b") and variant == "mt-madlad3b":
            base = model.removesuffix("-tt-madlad3b")
            r, _ = pair_rows(f"{base}/{w}", "orig", f"{model}/{w}", variant, lang, groups[(w, base, lang, "orig")], d, boot)
            rows += r
    return rows


def main(config_path: str, smoke: bool = False) -> None:
    import pandas as pd
    from joblib import Parallel, delayed

    from src.classify_sparse import PRED_COLUMNS, texts_by_variant

    os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per job; parallelism is across jobs
    paths = Paths(smoke=smoke)
    wcfg = load_config(config_path)
    cfg = load_config(ROOT / wcfg["base_config"])
    if smoke:
        cfg["variants"] = dict(list(cfg["variants"].items())[:2])
        cfg["grid"] = {"C": cfg["grid"]["C"][:1], "class_weight": cfg["grid"]["class_weight"][:1]}
        wcfg["bootstrap"] = {**wcfg["bootstrap"], "n_boot": 50}

    table = pd.read_parquet(paths.table)
    gold = {u: int(l) if not isinstance(l, str) else LABEL2ID[l] for u, l in zip(table["uid"], table["label"])}
    folds = pd.read_csv(paths.folds)
    folds["lang"] = folds["uid"].map(dict(zip(table["uid"], table["lang"])))
    prep = pd.read_parquet(paths.data / "processed" / "preprocessed.parquet")
    available = set(zip(prep["uid"], prep["variant"]))
    texts = texts_by_variant(prep, cfg)

    t0 = time.perf_counter()
    jobs = [(w, o, k) for w, o in wcfg["weightings"].items() for k in sorted(folds["fold"].unique())]
    print(f"sparse_weighting: {len(jobs)} jobs ({len(wcfg['weightings'])} weightings x folds), "
          f"{wcfg['n_jobs']} in parallel", flush=True)
    out = Parallel(n_jobs=wcfg["n_jobs"], verbose=0)(
        delayed(run_job)(w, o, k, folds[folds["fold"] == k], cfg, texts, gold, available, smoke) for w, o, k in jobs)
    pred = pd.concat([p for p, _ in out], ignore_index=True)
    sel = pd.concat([s for _, s in out], ignore_index=True)
    pred = pred[["weighting", "model"] + PRED_COLUMNS].sort_values(["weighting", "model", "lang", "variant", "uid"])
    if pred.duplicated(["weighting", "model", "uid", "variant"]).any():
        raise RuntimeError("a sentence was predicted twice for one weighting, model and variant (fold leakage?)")

    ref = wcfg["reference"]
    if not smoke:   # the TF-IDF run is the baseline: it must reproduce the committed predictions
        for model in pred["model"].unique():
            committed = pd.read_csv(paths.predictions(model)).set_index(["uid", "variant"]).sort_index()
            mine = pred[(pred["weighting"] == ref) & (pred["model"] == model)].set_index(["uid", "variant"]).sort_index()
            same = (committed["pred"] == mine["pred"]).mean() if len(committed) == len(mine) else 0.0
            print(f"  check: {model}/{ref} matches the committed predictions on {same:.2%} of {len(committed)} rows")
            if same < 1:
                raise RuntimeError(f"{model}/{ref} does not reproduce {paths.predictions(model).name}")

    out_dir = paths.predictions(wcfg["name"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(paths.predictions(wcfg["name"]), index=False)
    sel.to_csv(out_dir / f"{wcfg['name']}_selection.csv", index=False)
    save_config({**wcfg, "base": cfg}, out_dir, f"{wcfg['name']}_config.yaml")

    m = pd.DataFrame(metrics(pred, gold, ref, wcfg["bootstrap"]))
    mpath = paths.results / "metrics" / f"{wcfg['name']}.csv"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(mpath, index=False, float_format="%.5f")

    f1 = m[(m["metric"] == "macro_f1")].copy()
    f1[["model", "weighting"]] = f1["experiment"].str.split("/", expand=True)
    print("\nmacro-F1 by weighting")
    print(f1.pivot_table(index=["model", "lang", "variant"], columns="weighting", values="value").round(3).to_string())
    print(f"\nsparse_weighting: done in {time.perf_counter() - t0:.0f}s -> {paths.predictions(wcfg['name']).relative_to(ROOT)}, "
          f"{mpath.relative_to(ROOT)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
