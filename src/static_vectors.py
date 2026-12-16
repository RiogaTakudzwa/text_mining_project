"""Download aligned fastText vectors and keep only the words of our corpus (DECISIONS D29).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  configs/static.yaml, data/processed/preprocessed.parquet (from preprocess.py)
Writes: data/raw/fasttext_aligned/<lang>.npz   arrays `words` (V,) and `X` (V, 300), float32
        data/raw/fasttext_aligned/coverage.csv  share of corpus tokens that have a vector, per language

The files are streamed: a line is kept only if its word occurs in a text of that language in the preprocessed cache
(lowercased, punctuation dropped, as src/preprocess.make_text). Nothing else is written to disk. English is 5.7 GB.
"""
from __future__ import annotations

import time
import urllib.request

from src.common import Paths, load_config


def corpus_tokens(prep, text_lang: str) -> list[str]:
    from src.preprocess import make_text

    d = prep[prep["text_lang"] == text_lang]
    return [w for t, l in zip(d["tokens"], d["lemmas"]) for w in make_text(t, l, text_lang).split()]


def main(config_path: str, smoke: bool = False) -> None:
    import numpy as np
    import pandas as pd

    paths = Paths(smoke=smoke)
    cfg = load_config(config_path)
    prep = pd.read_parquet(paths.data / "processed" / "preprocessed.parquet")
    out_dir = paths.data / cfg["vectors_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    coverage = []
    for lang, url in cfg["vectors"].items():
        tokens = corpus_tokens(prep, lang)
        vocab = {w.encode("utf-8") for w in tokens}
        t0, words, rows, seen = time.perf_counter(), [], [], 0
        with urllib.request.urlopen(url) as r:
            n, dim = map(int, r.readline().split())
            for line in r:
                seen += 1
                word, _, rest = line.rstrip(b"\n").partition(b" ")
                if word in vocab:
                    vocab.discard(word)            # keep the first (most frequent) entry
                    words.append(word.decode("utf-8"))
                    rows.append(np.array(rest.split(), dtype=np.float32))
                if seen % 500_000 == 0:
                    print(f"  {lang}: {seen:,} of {n:,} lines, {len(words):,} kept "
                          f"({time.perf_counter() - t0:.0f}s)", flush=True)
                if smoke and seen >= 50_000:
                    break
        X = np.vstack(rows) if rows else np.zeros((0, dim), np.float32)
        np.savez(out_dir / f"{lang}.npz", words=np.array(words), X=X)
        found = set(words)
        cov_tok = float(np.mean([w in found for w in tokens]))
        types = set(tokens)
        coverage.append({"text_lang": lang, "types": len(types), "types_with_vector": len(found),
                         "token_coverage": round(cov_tok, 4)})
        print(f"{lang}: kept {len(words):,} of {len(types):,} word types; {cov_tok:.1%} of tokens have a vector "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    pd.DataFrame(coverage).to_csv(out_dir / "coverage.csv", index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset: stops after 50,000 lines per language")
    args = parser.parse_args()
    main(args.config, args.smoke)
