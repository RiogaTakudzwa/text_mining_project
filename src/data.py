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

from src.common import LABEL2ID, LABELS, ROOT, Paths, load_config, save_config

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


def text_key(sentences: "pd.Series") -> "pd.Series":
    """Case- and punctuation-insensitive form of a sentence, for finding near-duplicates."""
    return sentences.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def make_groups(part: "pd.DataFrame") -> "pd.Series":
    """Rows that must stay in the same fold: one document (D13: a document is only identified within a
    split), merged with any other row whose sentence is a near-duplicate (e.g. the MPs' oath)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    docs = "doc:" + part["lang"] + "-" + part["orig_split"] + "-" + part["document_id"].astype(str)
    for doc, key in zip(docs, "text:" + text_key(part["sentence"])):
        parent[find(doc)] = find(key)
    return docs.map(find)


def make_folds(table: "pd.DataFrame", cfg: dict, seed: int) -> "pd.DataFrame":
    """Long-format fold assignments: fold, uid, role (DECISIONS D15).

    Evaluated languages (CZ, SL, EN; not their addtest rows) are split per language into n_splits
    folds, stratified by label and grouped (make_groups). Fold k = fold k of each language, so every
    fold mixes languages. Within each fold's training part, 1/dev_splits becomes dev, the same way.
    Every other usable row (SK, BCS, the additional test sets) is train in every fold.
    note_only rows are left out entirely.
    """
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold

    usable = table[~table["note_only"]]
    is_eval = usable["lang"].isin(cfg["eval_langs"]) & (usable["orig_split"] != "addtest")
    evaluated, extra = usable[is_eval], usable[~is_eval]

    parts = []
    for lang in cfg["eval_langs"]:
        part = evaluated[evaluated["lang"] == lang]
        groups = make_groups(part)
        outer = StratifiedGroupKFold(n_splits=cfg["n_splits"], shuffle=True, random_state=seed)
        for fold, (rest_i, test_i) in enumerate(outer.split(part, part["label"], groups)):
            rest = part.iloc[rest_i]
            inner = StratifiedGroupKFold(n_splits=cfg["dev_splits"], shuffle=True, random_state=seed)
            train_i, dev_i = next(inner.split(rest, rest["label"], groups.iloc[rest_i]))
            for role, uids in (("train", rest["uid"].iloc[train_i]), ("dev", rest["uid"].iloc[dev_i]),
                               ("test", part["uid"].iloc[test_i])):
                parts.append(pd.DataFrame({"fold": fold, "uid": uids.values, "role": role}))
    for fold in range(cfg["n_splits"]):
        parts.append(pd.DataFrame({"fold": fold, "uid": extra["uid"].values, "role": "train"}))

    folds = pd.concat(parts, ignore_index=True)
    order = pd.Series(range(len(table)), index=table["uid"])  # sort like the table: stable, diffable file
    folds = folds.assign(_pos=folds["uid"].map(order)).sort_values(["fold", "_pos"])
    return folds.drop(columns="_pos").reset_index(drop=True)


def check_folds(folds: "pd.DataFrame", table: "pd.DataFrame", cfg: dict) -> None:
    """Leakage check (WORKPLAN M0). Collects every problem, then raises."""
    import pandas as pd

    t = table.set_index("uid")
    problems = []
    if not folds["uid"].isin(t.index).all():
        problems.append("uids that are not in the table")
    if t.loc[folds["uid"], "note_only"].any():
        problems.append("note_only rows in the folds")
    if folds.duplicated(["fold", "uid"]).any():
        problems.append("a uid with two roles in the same fold")

    tested = folds[folds["role"] == "test"]
    evaluated = t[~t["note_only"] & t["lang"].isin(cfg["eval_langs"]) & (t["orig_split"] != "addtest")]
    counts = tested["uid"].value_counts()
    if set(counts.index) != set(evaluated.index) or (counts != 1).any():
        problems.append("an evaluated sentence that is not in exactly one test fold")
    held = folds[folds["role"] != "train"]
    if not t.loc[held["uid"], "lang"].isin(cfg["eval_langs"]).all():
        problems.append("a non-evaluated sentence in dev or test")

    groups = make_groups(evaluated.reset_index())
    groups.index = evaluated.index
    keys = text_key(t["sentence"])
    for fold, f in folds.groupby("fold"):
        roles = f.set_index("uid")["role"]
        g = pd.DataFrame({"group": groups.reindex(roles.index), "role": roles}).dropna()
        if (g.groupby("group")["role"].nunique() > 1).any():
            problems.append(f"fold {fold}: a document or near-duplicate split across roles")
        by_role = {r: set(keys.loc[roles.index[roles == r]]) for r in ("train", "dev", "test")}
        if by_role["test"] & (by_role["train"] | by_role["dev"]) or by_role["dev"] & by_role["train"]:
            problems.append(f"fold {fold}: the same sentence text in two roles")
    if problems:
        raise AssertionError("Leakage check failed: " + "; ".join(problems))


def write_or_verify_folds(folds: "pd.DataFrame", path: Path) -> None:
    """Never overwrite committed folds (WORKPLAN §3): if the file exists, the regenerated folds must match."""
    import pandas as pd

    if path.exists():
        old = pd.read_csv(path)
        if old.equals(folds):
            print(f"Folds match the existing {path.relative_to(ROOT)}")
            return
        raise RuntimeError(
            f"Regenerated folds differ from {path.relative_to(ROOT)}. The folds must never change silently: "
            "every result depends on them. Usually this means a different scikit-learn version or changed "
            "data. If the change is intended, delete the file, rerun, and redo every downstream stage.")
    path.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(path, index=False)
    print(f"Wrote {path.relative_to(ROOT)}")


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

    folds = make_folds(table, config["folds"], config["seed"])
    check_folds(folds, table, config["folds"])
    print("Leakage check passed")
    write_or_verify_folds(folds, paths.folds)
    save_config(config, paths.folds.parent)

    test = folds[folds["role"] == "test"].merge(table[["uid", "lang", "label"]], on="uid")
    summary = test.groupby(["lang", "fold"])["label"].value_counts().unstack(fill_value=0)
    summary.columns = [LABELS[c] for c in summary.columns]
    print("Test sentences per fold:\n" + summary.to_string())
    print("Roles per fold:\n" + folds.groupby(["fold", "role"]).size().unstack().to_string())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
