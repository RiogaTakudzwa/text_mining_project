"""TF-IDF + truncated SVD vectors per language: the representation for the clustering baseline.

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  preprocessed cache (from preprocess.py), assignments.csv
Writes: results/embeddings/tfidf_svd/

One space per (language, text variant), fitted on that text set alone (PROJECT.md 3.3, Baseline): Czech originals get
a Czech vocabulary, their MADLAD translations an English one, and so on. An original and its translation therefore
live in different spaces, so only clusterings can be compared (ARI), not points (no pair co-assignment).

Which sentences: every evaluated sentence, i.e. the ones in a test fold (D15), the same set and order as embed.py
(uids sorted), so row i is the same sentence in every file of a language.
Clustering uses no labels, so the vectoriser is fitted on all of these texts; no label or fold information enters.

Output: results/embeddings/tfidf_svd/<lang>_<variant>.npz  arrays `uids` (N,) and `X` (N, d), float32, L2-normalised
(WORKPLAN §3). Not committed: regenerates on CPU in under a minute.
"""
from __future__ import annotations

from src.common import Paths, load_config, save_config


def main(config_path: str, smoke: bool = False) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    from src.preprocess import make_text

    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)

    prep_path = paths.data / "processed" / "preprocessed.parquet"
    if not prep_path.exists():
        raise FileNotFoundError(f"{prep_path} is missing: run the preprocess stage first")
    prep = pd.read_parquet(prep_path).set_index(["uid", "variant"])
    folds = pd.read_csv(paths.folds)
    evaluated = set(folds.loc[folds["role"] == "test", "uid"])
    table = pd.read_parquet(paths.table)

    jobs = []
    for lang, own in cfg["originals"].items():
        uids = sorted(evaluated & set(table.loc[table["lang"] == lang, "uid"]))
        jobs.append((lang, own, uids))
        if lang in cfg["translated_langs"]:
            jobs += [(lang, f"mt-{s}", uids) for s in cfg["mt_systems"]]

    out_dir = paths.results / "embeddings" / cfg["space"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tf = dict(cfg["tfidf"])
    tf["ngram_range"] = tuple(tf["ngram_range"])
    for lang, variant, uids in jobs:
        have = [u for u in uids if (u, variant) in prep.index]
        if len(have) < len(uids):
            if not smoke:
                raise RuntimeError(f"{lang} {variant}: {len(uids) - len(have)} evaluated sentences are not in the "
                                   "preprocessed cache; rerun the preprocess stage")
            uids = have  # smoke runs have translations for only some sentences
        if not uids:
            print(f"  skip {lang}_{variant}: no texts")
            continue
        rows = prep.loc[[(u, variant) for u in uids]]
        texts = [make_text(t, l, tl, keep_negations=cfg.get("keep_negations", True), **cfg["text"])
                 for t, l, tl in zip(rows["tokens"], rows["lemmas"], rows["text_lang"])]
        opts = dict(tf, min_df=1, max_df=1.0) if smoke else tf  # a few dozen texts: keep every word
        vec = TfidfVectorizer(analyzer="word", tokenizer=str.split, token_pattern=None, lowercase=False, **opts)
        T = vec.fit_transform(texts)
        n_comp = min(cfg["svd_components"], T.shape[1] - 1, T.shape[0] - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=cfg.get("seed", 0))
        X = normalize(svd.fit_transform(T)).astype(np.float32)
        np.savez_compressed(out_dir / f"{lang}_{variant}.npz", uids=np.array(uids), X=X)
        print(f"  {lang}_{variant:12} {len(uids):5} texts  vocab {T.shape[1]:6}  SVD {n_comp} dims, "
              f"explained variance {svd.explained_variance_ratio_.sum():.2f}", flush=True)
    save_config(cfg, out_dir, "config.yaml")
    print(f"embed_sparse: wrote {out_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
