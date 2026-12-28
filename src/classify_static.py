"""Averaged static word vectors + logistic regression, per language (DECISIONS D29).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  configs/static.yaml, data/raw/fasttext_aligned/ (from static_vectors.py), preprocessed cache,
        parlasent.parquet, assignments.csv
Writes: results/predictions/static_aligned.csv           model, uid, lang, variant, fold, pred, p_neg, p_neu, p_pos
        results/predictions/static_aligned_selection.csv  dev macro-F1 of every C / class_weight tried
        results/metrics/static_aligned.csv               macro-F1 [CI] per model and text; same-model pairs
        results/metrics/static_aligned_coverage.csv      share of tokens with a vector, per language and text

A sentence is the mean of the aligned fastText vectors of its tokens (lowercased, punctuation dropped; tokens with no
vector are skipped, a sentence with none is the zero vector). The vectors for Czech, Slovenian and English share one
space, so, as with XLM-R, a model trained on Czech originals can read their English translations: the same model
labels both texts of a sentence (H1). Setups, per fold (D15), mirroring the per-language XLM-R models (D22):
  * <lang>      trained on the originals            -> scores orig, mt-madlad3b, mt-nllb600m
  * <lang>-tt   trained on the MADLAD English of the same training rows -> scores the same three texts
  * EN          trained on native English           -> scores native (the control)
Each fold's dev rows pick C and class_weight (dev macro-F1); the scaler is fitted on the training rows only.

Centring (config `centring`). Averaged vectors carry a language-specific offset: the mean Czech sentence and the mean
English sentence point in nearly unrelated directions, so a model trained on Czech labels most translations Neutral.
`per_text` subtracts from every text form (orig, mt-<system>, native) its mean over the fold's training rows, which
uses no labels and no test rows (as Libovický et al., 2020, for multilingual BERT). Models are named <setup>/per_text.
Both are reported: `none` is the plain representation, `per_text` the one that lets the same model read both texts.
"""
from __future__ import annotations

import time

from src.common import LABEL2ID, Paths, load_config, save_config

PRED_COLUMNS = ["model", "uid", "lang", "variant", "fold", "pred", "p_neg", "p_neu", "p_pos"]


def sentence_vectors(prep, vectors: dict):
    """{(uid, variant): mean vector}, and per-row token coverage."""
    import numpy as np

    from src.preprocess import make_text

    out, cov = {}, []
    for u, lang, v, tl, toks, lems in zip(prep["uid"], prep["lang"], prep["variant"], prep["text_lang"],
                                           prep["tokens"], prep["lemmas"]):
        index, X = vectors[tl]
        words = make_text(toks, lems, tl).split()
        ids = [index[w] for w in words if w in index]
        out[(u, v)] = X[ids].mean(0) if ids else np.zeros(X.shape[1], np.float32)
        cov.append({"lang": lang, "variant": v, "tokens": len(words), "with_vector": len(ids)})
    return out, cov


def fit_select(X_tr, y_tr, X_dev, y_dev, cfg):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    best, tried = None, []
    for C in cfg["grid"]["C"]:
        for cw in cfg["grid"]["class_weight"]:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=cw, max_iter=cfg["max_iter"]))
            clf.fit(X_tr, y_tr)
            f1 = f1_score(y_dev, clf.predict(X_dev), average="macro")
            tried.append({"C": C, "class_weight": cw or "none", "dev_macro_f1": round(f1, 4)})
            if best is None or f1 > best[0]:
                best = (f1, clf, len(tried) - 1)
    tried[best[2]]["kept"] = True
    return best[1], tried


def metrics(pred, gold, boot):
    from src.metrics_classification import pair_rows, score_rows

    pred = pred.assign(gold=pred["uid"].map(gold).astype(int))
    groups = {k: d for k, d in pred.groupby(["model", "lang", "variant"])}
    rows = []
    for (model, lang, variant), d in groups.items():
        rows += score_rows(model, lang, variant, d, boot)
        if variant not in ("orig", "native"):             # same model: original vs translation (H1)
            rows += pair_rows(model, "orig", model, variant, lang, groups[(model, lang, "orig")], d, boot)[0]
    for (model, lang, variant), d in groups.items():      # translate-train on MADLAD vs originals model on originals
        name, _, centring = model.partition("/")
        if name.endswith("-tt") and variant == "mt-madlad3b":
            base = name.removesuffix("-tt") + (f"/{centring}" if centring else "")
            rows += pair_rows(base, "orig", model, variant, lang, groups[(base, lang, "orig")], d, boot)[0]
    return rows


def main(config_path: str, smoke: bool = False) -> None:
    import numpy as np
    import pandas as pd

    from src.stats import set_seed

    paths = Paths(smoke=smoke)
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    if smoke:
        cfg["bootstrap"] = {**cfg["bootstrap"], "n_boot": 50}
    t0 = time.perf_counter()

    vec_dir = paths.data / cfg["vectors_dir"]
    vectors = {}
    for lang in cfg["vectors"]:
        z = np.load(vec_dir / f"{lang}.npz")
        vectors[lang] = ({w: i for i, w in enumerate(z["words"])}, z["X"])
    prep = pd.read_parquet(paths.data / "processed" / "preprocessed.parquet")
    sv, cov = sentence_vectors(prep, vectors)

    table = pd.read_parquet(paths.table)
    gold = {u: int(l) if not isinstance(l, str) else LABEL2ID[l] for u, l in zip(table["uid"], table["label"])}
    folds = pd.read_csv(paths.folds)
    folds["lang"] = folds["uid"].map(dict(zip(table["uid"], table["lang"])))
    mt = [f"mt-{s}" for s in cfg["mt_systems"]]
    v_tt = f"mt-{cfg['translate_train_system']}"

    preds, selection = [], []
    for fold in sorted(folds["fold"].unique()):
        f = folds[folds["fold"] == fold]

        def rows(lang, role):
            return [u for u in f.loc[(f["lang"] == lang) & (f["role"] == role), "uid"] if (u, "orig" if lang != "EN" else "native") in sv]

        setups = [("EN", "EN", "native", ["native"])]
        for lang in cfg["langs"]:
            setups += [(lang, lang, "orig", ["orig"] + mt), (f"{lang}-tt", lang, v_tt, ["orig"] + mt)]
        for base_model, lang, train_variant, test_variants in setups:
            tr, dv, te = rows(lang, "train"), rows(lang, "dev"), rows(lang, "test")
            if not smoke:
                tr = [u for u in tr if (u, train_variant) in sv]
                dv = [u for u in dv if (u, train_variant) in sv]
            # smoke only: untranslated training rows keep their original text, as in classify_xlmr
            key = {u: (u, train_variant) if (u, train_variant) in sv else (u, "orig") for u in tr + dv}
            for centring in cfg["centring"]:
                model = base_model if centring == "none" else f"{base_model}/{centring}"
                # per_text: subtract each text form's mean over this fold's training rows (no labels, no test rows)
                mu = {v: (np.mean([sv[(u, v)] for u in tr if (u, v) in sv], axis=0) if centring == "per_text" else 0.0)
                      for v in {train_variant, *test_variants}}
                X_tr = np.stack([sv[key[u]] for u in tr]) - mu[train_variant]
                X_dv = np.stack([sv[key[u]] for u in dv]) - mu[train_variant]
                clf, tried = fit_select(X_tr, [gold[u] for u in tr], X_dv, [gold[u] for u in dv], cfg)
                selection += [{"model": model, "fold": fold, "n_train": len(tr), **t} for t in tried]
                for variant in test_variants:
                    uids = [u for u in te if (u, variant) in sv]
                    if not uids:
                        continue
                    proba = clf.predict_proba(np.stack([sv[(u, variant)] for u in uids]) - mu[variant])
                    preds.append(pd.DataFrame({"model": model, "uid": uids, "lang": lang, "variant": variant,
                                               "fold": fold, "pred": proba.argmax(1), "p_neg": proba[:, 0].round(5),
                                               "p_neu": proba[:, 1].round(5), "p_pos": proba[:, 2].round(5)}))
                kept = next(t for t in tried if t.get("kept"))
                print(f"  fold {fold} {model:15} train {len(tr):5} dev {len(dv):4}  kept C={kept['C']}, "
                      f"{kept['class_weight']}: dev F1 {kept['dev_macro_f1']:.3f}", flush=True)

    pred = pd.concat(preds, ignore_index=True)[PRED_COLUMNS].sort_values(["model", "lang", "variant", "uid"])
    if pred.duplicated(["model", "uid", "variant"]).any():
        raise RuntimeError("a sentence was predicted twice by one model in one variant (fold leakage?)")
    name = cfg["model_name"]
    out_dir = paths.predictions(name).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(paths.predictions(name), index=False)
    pd.DataFrame(selection).to_csv(out_dir / f"{name}_selection.csv", index=False)
    save_config(cfg, out_dir, f"{name}_config.yaml")

    mdir = paths.results / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    m = pd.DataFrame(metrics(pred, gold, cfg["bootstrap"]))
    m.to_csv(mdir / f"{name}.csv", index=False, float_format="%.5f")
    c = pd.DataFrame(cov).groupby(["lang", "variant"])[["tokens", "with_vector"]].sum()
    c["token_coverage"] = (c["with_vector"] / c["tokens"]).round(4)
    c.reset_index().to_csv(mdir / f"{name}_coverage.csv", index=False)

    f1 = m[m["metric"] == "macro_f1"].pivot_table(index=["lang", "variant"], columns="experiment", values="value")
    print("\nmacro-F1\n" + f1.round(3).to_string())
    print("\ntoken coverage\n" + c["token_coverage"].to_string())
    print(f"\nclassify_static: done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
