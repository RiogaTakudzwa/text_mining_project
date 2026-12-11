"""Flag likely machine-translation failures, and draw the manual spot-check sample.

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet, data/translations/<system>/<lang>.jsonl
Writes: data/translations/<system>/qa.csv        one row per translation, signals + flags
        data/translations/<system>/spotcheck.csv  the sample the LLM judge reviews (never overwritten)

The flags find *failures* (content invented or dropped, loops), not sentiment changes: a faithful
translation that shifts sentiment is the effect we measure (H1) and must not be filtered out.
Flagged rows are kept; the analysis reports results with and without them (DECISIONS D16).
The spot-check sample (random rows per language, for an unbiased error rate, plus every flagged row) is judged
for fidelity by src/judge_translations.py, which reads the source language (DECISIONS D18).

Signals (thresholds in the config):
  labse_sim   cosine similarity of LaBSE embeddings of source and translation; low = meaning lost
  len_ratio   characters out / characters in; far from 1 = something dropped or added
  rep_src/out the most times any 3-word sequence occurs; a loop repeats more than the source does
  dup_output  the same translation as a different source sentence (two meanings collapsed into one)
"""
from __future__ import annotations

import re
from collections import Counter

from src.common import ROOT, Paths, get_device, load_config, save_config

SPOTCHECK_COLUMNS = ["uid", "lang", "label", "why", "src_text", "mt_text"]  # verdicts: judge/fidelity.csv


def max_ngram_repeat(text: str, n: int = 3) -> int:
    words = re.findall(r"[\w']+", text.lower())
    counts = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return max(counts.values(), default=0)


def text_key(s: "pd.Series") -> "pd.Series":
    return s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def labse_similarity(src: list[str], out: list[str], cfg: dict) -> "np.ndarray":
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cfg["labse_model"], revision=cfg["labse_revision"], device=get_device())
    a = model.encode(src, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    b = model.encode(out, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return (a * b).sum(axis=1)


def main(config_path: str, smoke: bool = False) -> None:
    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)

    import pandas as pd

    table = pd.read_parquet(paths.table).set_index("uid")
    for system in cfg["systems"]:  # every MT system is checked the same way (D20)
        check_system({**{k: v for k, v in cfg.items() if k != "systems"}, "system": system}, table, paths)


def check_system(cfg: dict, table, paths: Paths) -> None:
    import pandas as pd

    mt = pd.concat([pd.read_json(paths.translations(cfg["system"], lang), lines=True)
                    for lang in cfg["langs"]], ignore_index=True)
    mt["lang"] = mt["uid"].map(table["lang"])
    mt["label"] = mt["uid"].map(table["label"])
    if mt["lang"].isna().any():
        raise ValueError("Translations with uids that are not in the table: rerun translate after data.")

    print(f"Checking {len(mt)} translations ({cfg['system']})")
    mt["labse_sim"] = labse_similarity(mt["src_text"].tolist(), mt["mt_text"].tolist(), cfg).round(3)
    mt["len_ratio"] = (mt["mt_text"].str.len() / mt["src_text"].str.len()).round(3)
    mt["rep_src"] = mt["src_text"].map(max_ngram_repeat)
    mt["rep_out"] = mt["mt_text"].map(max_ngram_repeat)

    lo, hi = cfg["len_ratio_range"]
    mt["low_sim"] = mt["labse_sim"] < cfg["min_labse_sim"]
    mt["odd_length"] = (mt["len_ratio"] < lo) | (mt["len_ratio"] > hi)
    mt["loop"] = (mt["rep_out"] >= cfg["loop_min_repeats"]) & (mt["rep_out"] > mt["rep_src"])
    out_key, src_key = text_key(mt["mt_text"]), text_key(mt["src_text"])
    sources_per_output = src_key.groupby(out_key).transform("nunique")
    mt["dup_output"] = sources_per_output > 1
    flags = ["low_sim", "odd_length", "loop", "dup_output"]
    mt["flagged"] = mt[flags].any(axis=1)

    out_dir = paths.translations_dir(cfg["system"])
    qa = mt[["uid", "lang", "label", "labse_sim", "len_ratio", "rep_src", "rep_out", *flags, "flagged"]]
    qa.to_csv(out_dir / "qa.csv", index=False)
    save_config(cfg, out_dir, name="qa_config.yaml")
    print(f"Wrote {(out_dir / 'qa.csv').relative_to(ROOT)}")
    print(qa.groupby("lang")[[*flags, "flagged"]].sum().to_string())

    # Spot-check sample: random rows per language (an unbiased error rate) plus every flagged row.
    sheet = out_dir / "spotcheck.csv"
    if sheet.exists():
        print(f"{sheet.relative_to(ROOT)} exists and fixes the judged sample: left untouched")
        return
    n = cfg["spotcheck_random_per_lang"]
    random_uids = set(mt.groupby("lang", group_keys=False)
                        .apply(lambda g: g.sample(min(n, len(g)), random_state=cfg["seed"]))["uid"])
    pick = mt[mt["uid"].isin(random_uids) | mt["flagged"]].copy()
    pick["why"] = pick.apply(lambda r: ", ".join((["random"] if r["uid"] in random_uids else [])
                                                 + [f for f in flags if r[f]]), axis=1)
    pick[SPOTCHECK_COLUMNS].to_csv(sheet, index=False)
    print(f"Wrote {sheet.relative_to(ROOT)}: {len(pick)} sentences "
          f"({len(random_uids)} random, {int(pick['flagged'].sum())} flagged)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
