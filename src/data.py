"""Download ParlaSent, build the canonical table, create fixed 5-fold assignments.

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  Hugging Face classla/ParlaSent (cached in data/raw/)
Writes: data/processed/parlasent.parquet, data/folds/assignments.csv
"""
from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path

from src.common import LABEL2ID, ROOT, Paths, load_config, save_config

HF_REPO = "classla/ParlaSent"
# Pinned so every machine gets byte-identical data. To update: change the commit and the sizes below.
HF_REVISION = "0587c2b6499fbc68a7623439c2af2b24748968dc"
# File name -> size in bytes at HF_REVISION. The size check catches missing and truncated downloads.
RAW_FILES = {
    "ParlaSent_BCS.jsonl": 1185995,
    "ParlaSent_BCS_test.jsonl": 970784,
    "ParlaSent_CZ.jsonl": 1206601,
    "ParlaSent_EN.jsonl": 1154129,
    "ParlaSent_EN_test.jsonl": 962860,
    "ParlaSent_SK.jsonl": 1188707,
    "ParlaSent_SL.jsonl": 1122138,
}


def download_raw(raw_dir: Path | None = None) -> None:
    """Make sure every ParlaSent subset is in raw_dir (default data/raw/); download only what is missing.

    Standard library only, so setup_env.py can call it before the heavy dependencies are in place.
    """
    raw_dir = raw_dir or Paths().raw
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, size in RAW_FILES.items():
        dest = raw_dir / name
        if dest.exists() and dest.stat().st_size == size:
            print(f"  {name}: present")
            continue
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{name}"
        print(f"  {name}: {'wrong size, re-downloading' if dest.exists() else 'downloading'}", flush=True)
        tmp = dest.with_name(dest.name + ".part")  # renamed only when complete, so a crash never leaves a bad file
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out)
        if tmp.stat().st_size != size:
            tmp.unlink()
            raise RuntimeError(f"{name}: expected {size} bytes from {url}, got a different size. "
                               "The download was interrupted, or the pinned revision changed.")
        tmp.replace(dest)


# Raw file -> (lang, split). None: take the split from the file's own `split` column.
# The two *_test files are ParlaSent's "additional test sets" and have no split column.
SUBSETS = {
    "ParlaSent_CZ.jsonl": ("CZ", None),
    "ParlaSent_SL.jsonl": ("SL", None),
    "ParlaSent_EN.jsonl": ("EN", None),
    "ParlaSent_SK.jsonl": ("SK", None),
    "ParlaSent_BCS.jsonl": ("BCS", None),
    "ParlaSent_EN_test.jsonl": ("EN", "addtest"),
    "ParlaSent_BCS_test.jsonl": ("BCS", "addtest"),
}
COLUMNS = ["uid", "lang", "sentence", "label", "orig_split", "document_id", "sentence_id",
           "sentence_raw", "notes", "note_only", "label6", "annotator1", "annotator2"]
# The 6-level scale annotators used. `label` keeps the part after the underscore (DATA_NOTES):
# Negative + M_Negative -> Negative, N_Neutral + P_Neutral -> Neutral, M_Positive + Positive -> Positive.
LABELS6 = ["Negative", "M_Negative", "N_Neutral", "P_Neutral", "M_Positive", "Positive"]

_NOTE = re.compile(r"\[+[^\[\]]*(?:\]+|$)")  # [..] or [[..]] or [[..], or an opener running to the end
_GAP = "\x00"  # marks where a note was cut out


def extract_notes(text: str) -> tuple[str, list[str]]:
    """Split transcriber notes out of a sentence (DECISIONS D14). Returns (clean text, notes).

    Purely structural, no language rules: a note is bracketed text, [..] or [[..]], whatever the
    closing bracket looks like; an opener with no closer runs to the end of the sentence; a closer
    before any opener ends a note that began in the previous sentence (the sentence splitter cut it),
    so everything before it is note too. Notes are returned verbatim, brackets included, so nothing
    disappears without a trace. Only the spaces around a cut are tidied; the rest of the text is
    left exactly as it was. Anything else with brackets raises, so a new pattern gets looked at
    instead of guessed.
    """
    notes = []
    first_close, first_open = text.find("]"), text.find("[")
    if first_close != -1 and (first_open == -1 or first_close < first_open):
        end = first_close + len(text[first_close:]) - len(text[first_close:].lstrip("]"))
        notes.append(text[:end])
        text = _GAP + text[end:]
    notes += _NOTE.findall(text)
    clean = _NOTE.sub(_GAP, text)
    if "[" in clean or "]" in clean:
        raise ValueError(f"Unhandled bracket pattern: {text!r}")
    clean = re.sub(rf"{_GAP}(?:\s*{_GAP})+", _GAP, clean)        # back-to-back notes count as one cut
    clean = re.sub(rf"\s*{_GAP}\s*(?=[,.;:!?…]|$)", "", clean)  # "word [[note]]." -> "word."
    clean = re.sub(rf"^\s*{_GAP}\s*", "", clean)                # "[[note]] Word" -> "Word"
    clean = re.sub(rf"\s*{_GAP}\s*", " ", clean)                # "a [[note]] b"  -> "a b"
    return clean, [n.strip() for n in notes]


def build_table(raw_dir: Path) -> "pd.DataFrame":
    """One row per sentence, all subsets, with the columns in WORKPLAN §3.

    sentence is the speaker's words with transcriber notes taken out; the notes are in `notes`,
    the untouched text in `sentence_raw`, and rows that were only a note have note_only=True.

    uid = <lang>-<orig_split>-<document_id>-<sentence_id>, e.g. CZ-train-200-457.
    The split has to be part of it: ParlaSent reuses (document_id, sentence_id) pairs across
    train/dev/test for unrelated sentences (546 per subset), so those IDs are unique only within a split.
    """
    import pandas as pd

    parts = []
    for name, (lang, fixed_split) in SUBSETS.items():
        df = pd.read_json(raw_dir / name, lines=True, dtype={"document_id": int, "sentence_id": int})
        if len(df) != 2600:
            raise ValueError(f"{name}: expected 2600 rows, found {len(df)}")
        df["lang"] = lang
        df["orig_split"] = fixed_split or df["split"]
        parts.append(df)
    t = pd.concat(parts, ignore_index=True)
    # Main subsets: two annotators + a reconciled final label. Additional test sets: annotator1 is final.
    t["label6"] = t["reconciliation"].fillna(t["annotator1"])
    if "annotator2" not in t:
        t["annotator2"] = None
    if not t["label6"].isin(LABELS6).all() or (t["label6"].str.split("_").str[-1] != t["label"]).any():
        raise ValueError("6-level labels don't map onto the 3-class label as documented")

    unknown = set(t["label"]) - set(LABEL2ID)
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")
    t["label"] = t["label"].map(LABEL2ID).astype("int8")
    t["uid"] = (t["lang"] + "-" + t["orig_split"] + "-"
                + t["document_id"].astype(str) + "-" + t["sentence_id"].astype(str))

    dup = t.loc[t["uid"].duplicated(keep=False), "uid"]
    if len(dup):
        raise ValueError(f"{dup.nunique()} uids are not unique, e.g. {dup.iloc[0]}")
    if t["sentence"].isna().any() or (t["sentence"].str.strip() == "").any():
        raise ValueError("Empty sentences in the raw data")

    # sentence = what the speaker said (notes removed); sentence_raw = ParlaSent's text, which annotators saw.
    t["sentence_raw"] = t["sentence"]
    split = t["sentence_raw"].map(extract_notes)
    t["sentence"] = split.str[0]
    t["notes"] = split.str[1]
    # Nothing left but punctuation: a note, not speech. Kept and flagged; leave these out of the analysis.
    t["note_only"] = ~t["sentence"].str.contains(r"\w", regex=True)
    t.loc[t["note_only"], "sentence"] = ""
    return t[COLUMNS]


def smoke_subset(t: "pd.DataFrame", n: int, seed: int) -> "pd.DataFrame":
    """n random sentences from each (lang, orig_split) group, kept in table order."""
    keep = t.groupby(["lang", "orig_split"], group_keys=False).apply(
        lambda g: g.sample(min(n, len(g)), random_state=seed)).index
    return t.loc[sorted(keep)].reset_index(drop=True)


def main(config_path: str, smoke: bool = False) -> None:
    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    config = load_config(config_path)
    download_raw()  # always the real data/raw/: the smoke subset is drawn from the full files

    table = build_table(Paths().raw)
    if smoke:
        table = smoke_subset(table, config["smoke_per_group"], config["seed"])
    paths.table.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(paths.table, index=False)
    save_config(config, paths.table.parent)
    print(f"Wrote {paths.table.relative_to(ROOT)}: {len(table)} sentences")
    print(table.groupby(["lang", "orig_split"]).size().unstack(fill_value=0).to_string())
    has_notes = table["notes"].str.len() > 0
    print("Sentences with transcriber notes:", table[has_notes].groupby("lang").size().to_dict(),
          "| note-only (flagged note_only):", table[table["note_only"]].groupby("lang").size().to_dict())

    # Folds wait on DECISIONS O1 (group by document?), O2 (EN in the CV) and O3 (dev split).
    raise NotImplementedError("Fold assignments: settle DECISIONS O1-O3 first. The table is written.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
