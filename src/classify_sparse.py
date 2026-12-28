"""TF-IDF (word + char n-grams) + logistic regression baseline, one model per language.

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  parlasent.parquet, assignments.csv, translations, preprocessed cache
Writes: results/predictions/sparse_lr.csv

Design (DECISIONS D05, D15, O5)
-------------------------------
For every fold k, models are trained on fold k's `train` rows, selected on its `dev` rows and
score its `test` rows, so each evaluated sentence gets exactly one out-of-fold prediction.

Training setups, all per language:
  * CZ model  (Czech originals)    -> scores CZ originals                       (variant orig)
  * SL model  (Slovenian originals) -> scores SL originals                      (variant orig)
  * EN model  (native English)      -> scores EN native, and the English translations of
                                       the CZ/SL test rows of the same fold      (native, mt-<system>)
  * translate-train (O5): CZ and SL models trained on the MADLAD English of their training rows
                          -> score the translations of their test rows          (mt-<system>)

A sparse model only knows the words of its training language, so originals and translations can
never be scored by the same TF-IDF model. The EN model's comparison (CZ model on originals vs EN model
on translations) mixes the effect of translation with the move from Czech/Slovenian to UK parliament
data (D05). Translate-train removes that: same sentences, same labels, only the language changes.

Model selection: per fold and setup, every preprocessing variant x C x class_weight in the config
is fitted on train and scored on dev (macro-F1). The best combination labels the test rows.
The TF-IDF vocabulary and IDF weights are fitted on the training rows only, inside each fold.

Outputs
  results/predictions/<model>.csv            uid, lang, variant, fold, pred, p_neg, p_neu, p_pos (WORKPLAN §3)
  results/predictions/<model>_ablation.csv   the same, plus `prep`: every preprocessing variant's test
                                             predictions (with C and class_weight chosen on dev), for report 4.1
  results/predictions/<model>_selection.csv  dev macro-F1 of every combination tried, and which one was kept
  results/predictions/<model>_config.yaml    the config used
"""
from __future__ import annotations

import time

from src.common import LABEL2ID, Paths, load_config, save_config

PRED_COLUMNS = ["uid", "lang", "variant", "fold", "pred", "p_neg", "p_neu", "p_pos"]


def build_vectorizer(feat_cfg: dict):
    """Word + character TF-IDF, concatenated."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    word = dict(feat_cfg["word"])
    char = dict(feat_cfg["char"])
    word["ngram_range"] = tuple(word["ngram_range"])
    char["ngram_range"] = tuple(char["ngram_range"])
    # the text is already tokenised and lowercased by make_text(): split on spaces only
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", token_pattern=None, tokenizer=str.split, lowercase=False, **word)),
        ("char", TfidfVectorizer(lowercase=False, **char)),
    ])


def texts_by_variant(prep, cfg: dict) -> dict[str, dict[tuple[str, str], str]]:
    """{prep variant: {(uid, text variant): text}} for every row of the preprocessed cache."""
    from src.preprocess import make_text

    out = {}
    for name, opts in cfg["variants"].items():
        out[name] = {
            (u, v): make_text(t, l, tl, keep_negations=cfg.get("keep_negations", True), **opts)
            for u, v, t, l, tl in zip(prep["uid"], prep["variant"], prep["tokens"], prep["lemmas"], prep["text_lang"])
        }
    return out


def run_setup(name, train, dev, tests, texts, gold, cfg, fold):
    """Train one setup in one fold; return (best predictions, ablation predictions, selection rows).

    train, dev: lists of (uid, text variant). tests: list of (uid, lang, text variant) to score.
    """
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score

    y_tr = np.array([gold[u] for u, _ in train])
    y_dev = np.array([gold[u] for u, _ in dev])
    selection, by_prep = [], {}
    for prep_name, prep_texts in texts.items():
        vec = build_vectorizer(cfg["features"])
        X_tr = vec.fit_transform([prep_texts[k] for k in train])          # fitted on train only
        X_dev = vec.transform([prep_texts[k] for k in dev])
        X_te = vec.transform([prep_texts[(u, v)] for u, _, v in tests])
        best = None
        for C in cfg["grid"]["C"]:
            for cw in cfg["grid"]["class_weight"]:
                clf = LogisticRegression(C=C, class_weight=cw, max_iter=cfg.get("max_iter", 3000))
                clf.fit(X_tr, y_tr)
                f1 = f1_score(y_dev, clf.predict(X_dev), average="macro")
                selection.append({"setup": name, "fold": fold, "prep": prep_name, "C": C,
                                  "class_weight": cw or "none", "dev_macro_f1": round(f1, 4),
                                  "n_train": len(train), "n_features": X_tr.shape[1]})
                if best is None or f1 > best[0]:
                    best = (f1, clf, len(selection) - 1)
        f1, clf, best_row = best
        proba = clf.predict_proba(X_te)
        assert list(clf.classes_) == [0, 1, 2], "every class must occur in the training rows"
        by_prep[prep_name] = (f1, best_row, pd.DataFrame({
            "uid": [u for u, _, _ in tests], "lang": [l for _, l, _ in tests],
            "variant": [v for _, _, v in tests], "fold": fold, "pred": proba.argmax(1),
            "p_neg": proba[:, 0].round(5), "p_neu": proba[:, 1].round(5), "p_pos": proba[:, 2].round(5),
        }))
    best_prep = max(by_prep, key=lambda p: by_prep[p][0])  # ties: the first variant in the config wins
    sel = pd.DataFrame(selection)
    sel["kept"] = ""  # "best": labels the test rows; "variant": best C/class_weight for that variant (ablation)
    for prep_name, (_, row, _) in by_prep.items():
        sel.loc[row, "kept"] = "best" if prep_name == best_prep else "variant"
    ablation = pd.concat([df.assign(prep=p) for p, (_, _, df) in by_prep.items()], ignore_index=True)
    return by_prep[best_prep][2], ablation, sel


def main(config_path: str, smoke: bool = False) -> None:
    import pandas as pd
    from sklearn.metrics import f1_score

    from src.stats import set_seed

    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)
    set_seed(cfg.get("seed", 0))
    if smoke:  # smallest run that exercises the code
        cfg["variants"] = dict(list(cfg["variants"].items())[:2])
        cfg["grid"] = {"C": cfg["grid"]["C"][:1], "class_weight": cfg["grid"]["class_weight"][:1]}

    table = pd.read_parquet(paths.table)
    # data.py stores labels as ids (Negative=0, Neutral=1, Positive=2); accept names too
    gold = {u: int(l) if not isinstance(l, str) else LABEL2ID[l] for u, l in zip(table["uid"], table["label"])}
    lang_of = dict(zip(table["uid"], table["lang"]))
    folds = pd.read_csv(paths.folds)
    folds["lang"] = folds["uid"].map(lang_of)
    prep_path = paths.data / "processed" / "preprocessed.parquet"
    if not prep_path.exists():
        raise FileNotFoundError(f"{prep_path} is missing: run the preprocess stage first")
    prep = pd.read_parquet(prep_path)
    available = set(zip(prep["uid"], prep["variant"]))

    t0 = time.perf_counter()
    texts = texts_by_variant(prep, cfg)
    print(f"classify_sparse: {len(prep)} cached texts x {len(texts)} preprocessing variants "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)

    mt_variants = [f"mt-{s}" for s in cfg["mt_systems"]]
    tt = cfg.get("translate_train", {})
    outputs = {cfg["model_name"]: ([], [], [])}
    if tt.get("enabled"):
        outputs[tt["model_name"]] = ([], [], [])

    for fold in sorted(folds["fold"].unique()):
        f = folds[folds["fold"] == fold]

        def rows(lang, role):
            # only rows the preprocessed cache has (note-only rows and the additional test sets are not in it)
            return [u for u in f.loc[(f["lang"] == lang) & (f["role"] == role), "uid"]]

        setups = []  # (output file, setup name, train, dev, tests)
        for lang in cfg["langs"]:
            own = "native" if lang == "EN" else "orig"
            train = [(u, own) for u in rows(lang, "train") if (u, own) in available]
            dev = [(u, own) for u in rows(lang, "dev") if (u, own) in available]
            tests = [(u, lang, own) for u in rows(lang, "test")]
            if lang == "EN":  # D05: the EN model scores the translations of this fold's CZ/SL test rows
                tests += [(u, other, v) for other in cfg["langs"] if other != "EN"
                          for v in mt_variants for u in rows(other, "test")]
            setups.append((cfg["model_name"], lang, train, dev, tests))
            if tt.get("enabled") and lang != "EN":  # O5: the same sentences, as MADLAD English
                v_tt = f"mt-{tt['system']}"
                setups.append((tt["model_name"], f"{lang}-tt", [(u, v_tt) for u, _ in train],
                               [(u, v_tt) for u, _ in dev], [(u, lang, v) for v in mt_variants for u in rows(lang, "test")]))

        for out_name, setup, train, dev, tests in setups:
            missing = [(u, v) for u, _, v in tests if (u, v) not in available]
            if smoke:  # a smoke run may have translations for only some sentences
                tests = [t for t in tests if (t[0], t[2]) in available]
                # untranslated training rows keep their original text, as in classify_xlmr: too few translations for five folds
                train = [t if t in available else (t[0], "orig") for t in train]
                dev = [t if t in available else (t[0], "orig") for t in dev]
            elif missing:
                raise RuntimeError(f"{len(missing)} test texts are not in the preprocessed cache, e.g. {missing[:3]}. "
                                   "Rerun the preprocess stage.")
            t1 = time.perf_counter()
            best, ablation, sel = run_setup(setup, train, dev, tests, texts, gold, cfg, fold)
            for acc, df in zip(outputs[out_name], (best, ablation, sel)):
                acc.append(df)
            kept = sel[sel["kept"] == "best"].iloc[0]
            print(f"  fold {fold}  {setup:6}  train {len(train):5}  dev {len(dev):4}  test {len(tests):5}  "
                  f"kept {kept['prep']}, C={kept['C']}, {kept['class_weight']}: dev F1 {kept['dev_macro_f1']:.3f}  "
                  f"({time.perf_counter() - t1:.0f}s)", flush=True)

    out_dir = paths.predictions(cfg["model_name"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (best, ablation, sel) in outputs.items():
        best = pd.concat(best, ignore_index=True)[PRED_COLUMNS].sort_values(["lang", "variant", "uid"])
        if best.duplicated(["uid", "variant"]).any():
            raise RuntimeError(f"{name}: a sentence was predicted twice in the same variant (fold leakage?)")
        best.to_csv(paths.predictions(name), index=False)
        pd.concat(ablation, ignore_index=True)[PRED_COLUMNS + ["prep"]].sort_values(
            ["prep", "lang", "variant", "uid"]).to_csv(out_dir / f"{name}_ablation.csv", index=False)
        pd.concat(sel, ignore_index=True).to_csv(out_dir / f"{name}_selection.csv", index=False)
        save_config(cfg, out_dir, f"{name}_config.yaml")

        # quick look only; the reported numbers come from metrics_classification.py
        best["gold"] = best["uid"].map(gold)
        print(f"\n{name}: out-of-fold macro-F1 (quick check)")
        summary = best.groupby(["lang", "variant"]).apply(
            lambda d: f1_score(d["gold"], d["pred"], average="macro"), include_groups=False)
        print(summary.round(3).to_string())
    print(f"\nclassify_sparse: done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
