"""Per-language preprocessing for sparse models only (tokenise, lowercase, stop-words, lemmatise).

Owner: Classical track (Giorgio)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet, data/translations/
Writes: cached preprocessed text (data/processed/)

What this stage does, and what it leaves to the models
-----------------------------------------------------
It runs the slow, language-specific part once and caches it: Stanza tokenises and lemmatises every
text the sparse models will see. That is the CZ, SL and EN originals, plus the English translations
of every CZ/SL sentence (each MT system in the config).

The cheap, optional steps (lowercasing, stop-word removal, using lemmas instead of word forms) are
**not** applied here. `make_text()` applies them on the fly. That way classify_sparse.py and
embed_sparse.py can compare preprocessing variants (the ablation in report 4.1) without rerunning
Stanza. Transformers never use this file: they get the raw sentence (D04).

Output: data/processed/preprocessed.parquet, one row per (uid, variant):
    uid, lang, variant, text_lang, tokens, lemmas, backend
`lang` is the ParlaSent subset (CZ, SL, EN); `variant` is orig / native / mt-<system> (WORKPLAN §3);
`text_lang` is the language the text is actually in (cs, sl, en): a translation of a CZ sentence
has lang=CZ, variant=mt-madlad3b, text_lang=en. `tokens` and `lemmas` are lists of the same length.

The cache is incremental: rows already in the file are kept, only missing (uid, variant) pairs are processed.
"""
from __future__ import annotations

import json
import re
import time

from src.common import Paths, load_config, save_config

# ParlaSent subset -> language of its original text (Stanza / spaCy codes)
TEXT_LANG = {"CZ": "cs", "SL": "sl", "EN": "en"}

# Negation and polarity words that the spaCy stop-word lists contain. Removing them can flip the
# sentiment of a sentence ("not good" -> "good"), so by default they are kept (config: keep_negations).
NEGATIONS = {
    "cs": {"ne", "nikoli", "nic", "nikdo", "nikdy", "žádný", "žádná", "žádné", "bez", "ani", "nebyl", "není",
           "nemá", "nelze"},
    "sl": {"ne", "ni", "nič", "nihče", "nikoli", "nikdar", "noben", "nobena", "nobeno", "brez", "niti", "niso",
           "nisem", "nima"},
    "en": {"not", "no", "never", "nobody", "none", "nothing", "nor", "neither", "without", "cannot", "n't"},
}


def stop_words(text_lang: str, keep_negations: bool = True) -> set[str]:
    """spaCy's stop-word list for the language (lowercase), optionally without negation words."""
    if text_lang == "cs":
        from spacy.lang.cs.stop_words import STOP_WORDS
    elif text_lang == "sl":
        from spacy.lang.sl.stop_words import STOP_WORDS
    elif text_lang == "en":
        from spacy.lang.en.stop_words import STOP_WORDS
    else:
        raise ValueError(f"no stop-word list for {text_lang!r}")
    words = {w.lower() for w in STOP_WORDS}
    return words - NEGATIONS[text_lang] if keep_negations else words


_PUNCT = re.compile(r"^\W+$")


def make_text(tokens, lemmas, text_lang: str, *, lowercase: bool = True, lemmatize: bool = False,
              remove_stopwords: bool = False, keep_negations: bool = True, drop_punct: bool = True,
              _cache: dict = {}) -> str:
    """Turn one cached row into the string a TF-IDF vectoriser reads, for one preprocessing variant."""
    key = (text_lang, keep_negations)
    if remove_stopwords and key not in _cache:
        _cache[key] = stop_words(text_lang, keep_negations)
    stops = _cache.get(key, set())
    out = []
    for tok, lem in zip(tokens, lemmas):
        word = lem if lemmatize and lem else tok
        if lowercase:
            word = word.lower()
        if drop_punct and _PUNCT.match(word):
            continue
        if remove_stopwords and (tok.lower() in stops or word.lower() in stops):
            continue
        out.append(word)
    return " ".join(out)


# --------------------------------------------------------------------------------------------------
# Tokenisers / lemmatisers
# --------------------------------------------------------------------------------------------------

class StanzaBackend:
    """Stanza tokenize + pos + lemma, one pipeline per language. Each input is treated as one sentence."""

    def __init__(self, device: str = "cpu", batch_size: int = 64):
        self.device = device
        self.batch_size = batch_size
        self._pipes = {}

    def _pipe(self, text_lang: str):
        if text_lang not in self._pipes:
            import stanza

            kwargs = dict(tokenize_no_ssplit=True, use_gpu=self.device == "cuda", verbose=False,
                          pos_batch_size=self.batch_size * 50, lemma_batch_size=self.batch_size * 50)
            try:
                pipe = stanza.Pipeline(text_lang, processors="tokenize,mwt,pos,lemma", **kwargs)
            except Exception:  # languages without a multi-word-token model
                pipe = stanza.Pipeline(text_lang, processors="tokenize,pos,lemma", **kwargs)
            self._pipes[text_lang] = pipe
        return self._pipes[text_lang]

    def __call__(self, texts: list[str], text_lang: str) -> list[tuple[list[str], list[str]]]:
        import stanza

        pipe = self._pipe(text_lang)
        out = []
        for start in range(0, len(texts), self.batch_size):
            docs = pipe([stanza.Document([], text=t) for t in texts[start:start + self.batch_size]])
            for doc in docs:
                words = [w for s in doc.sentences for w in s.words]
                out.append(([w.text for w in words], [w.lemma or w.text for w in words]))
        return out


class SimpleBackend:
    """Regex tokeniser, lemma = word form. Only for quick tests without the Stanza models; never for results."""

    _TOKEN = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]", re.UNICODE)

    def __call__(self, texts: list[str], text_lang: str) -> list[tuple[list[str], list[str]]]:
        out = []
        for t in texts:
            toks = self._TOKEN.findall(t)
            out.append((toks, list(toks)))
        return out


# --------------------------------------------------------------------------------------------------
# Which texts to process
# --------------------------------------------------------------------------------------------------

def collect_texts(paths: Paths, cfg: dict):
    """All (uid, lang, variant, text_lang, text) rows the sparse models need, as a DataFrame."""
    import pandas as pd

    table = pd.read_parquet(paths.table)
    table = table[table["lang"].isin(cfg["langs"]) & ~table["note_only"]]
    if not cfg.get("include_addtest", False):
        table = table[table["orig_split"] != "addtest"]  # never evaluated; see D15 and configs/preprocess.yaml
    frames = []
    for lang, part in table.groupby("lang"):
        frames.append(pd.DataFrame({
            "uid": part["uid"], "lang": lang, "variant": "native" if lang == "EN" else "orig",
            "text_lang": TEXT_LANG[lang], "text": part["sentence"],
        }))
    keep = set(table["uid"])
    for system in cfg.get("mt_systems", []):
        for lang in cfg.get("translated_langs", []):
            path = paths.translations(system, lang)
            if paths.smoke and not path.exists():  # smoke runs on CPU can reuse the committed translations
                path = Paths().translations(system, lang)
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: translations come from the translate stage")
            rows = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["uid"] in keep:
                        rows.append((r["uid"], r["mt_text"]))
            frames.append(pd.DataFrame({
                "uid": [u for u, _ in rows], "lang": lang, "variant": f"mt-{system}",
                "text_lang": "en", "text": [t for _, t in rows],
            }))
    return pd.concat(frames, ignore_index=True)


def main(config_path: str, smoke: bool = False) -> None:
    import pandas as pd

    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)
    out_path = paths.data / "processed" / "preprocessed.parquet"

    todo = collect_texts(paths, cfg)
    cached = pd.read_parquet(out_path) if out_path.exists() else None
    if cached is not None and set(cached["backend"]) != {cfg["backend"]}:
        print("preprocess: cache was made with another backend; rebuilding it")
        cached = None
    if cached is not None:
        done = set(zip(cached["uid"], cached["variant"]))
        todo = todo[[(u, v) not in done for u, v in zip(todo["uid"], todo["variant"])]]
    print(f"preprocess: {len(todo)} texts to process"
          + (f", {len(cached)} already cached" if cached is not None else ""), flush=True)

    if cfg["backend"] == "stanza":
        from src.common import get_device

        backend = StanzaBackend(device=get_device(), batch_size=cfg.get("batch_size", 64))
    elif cfg["backend"] == "simple":
        print("preprocess: WARNING backend=simple (regex tokens, no lemmas). For tests only.")
        backend = SimpleBackend()
    else:
        raise ValueError(f"unknown backend {cfg['backend']!r}")

    new = []
    for (text_lang, variant), part in todo.groupby(["text_lang", "variant"], sort=False):
        t0 = time.perf_counter()
        result = backend(part["text"].tolist(), text_lang)
        part = part.drop(columns="text").copy()
        part["tokens"] = [r[0] for r in result]
        part["lemmas"] = [r[1] for r in result]
        part["backend"] = cfg["backend"]
        new.append(part)
        print(f"  {variant:12} {text_lang}: {len(part):5} texts in {time.perf_counter() - t0:6.1f}s", flush=True)

    frames = ([cached] if cached is not None else []) + new
    if not frames:
        print("preprocess: nothing to do")
        return
    out = pd.concat(frames, ignore_index=True).sort_values(["lang", "variant", "uid"]).reset_index(drop=True)
    if out.duplicated(["uid", "variant"]).any():
        raise RuntimeError("preprocess: duplicate (uid, variant) rows in the cache")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    save_config(cfg, out_path.parent, "preprocess_config.yaml")
    print(f"preprocess: wrote {len(out)} rows to {out_path}")
    print(out.groupby(["lang", "variant"]).size().to_string())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
