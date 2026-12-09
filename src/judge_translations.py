"""Judge translation fidelity with an LLM that reads the source sentence (DECISIONS D18).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet, data/translations/<system>/{<lang>.jsonl, qa.csv, spotcheck.csv}
Writes: data/translations/<system>/judge/
          judgments.jsonl   every API answer, append-only; it is also the cache, so nothing is paid for twice
          fidelity.csv      one row per judged translation: verdict, error types, a literal gloss of the source
          calibration.csv   planted errors and unchanged controls, with what the judge said about them
          judge_config.yaml

Neither of us reads Czech or Slovenian, so translation quality is checked by Claude, which sees the source and
the English and reports fidelity errors (omission, addition, mistranslation, names, numbers, negation, ...).
It judges meaning only, never sentiment: whether sentiment survives translation is the experiment (H1), and
is studied afterwards in the error analysis. To know how far the judge can be trusted, errors are planted in
translations that are probably good (negation flipped, a clause dropped, a name or number changed, an
evaluative clause added) and mixed with unchanged controls; calibration.csv shows how many it catches.

This is not a run_pipeline stage: it needs Claude API credentials and costs money. Its outputs are committed.
    python -m src.judge_translations --config configs/judge_translations.yaml           # plan: counts, cost, no API calls
    python -m src.judge_translations --config configs/judge_translations.yaml --run --limit 10   # pilot
    python -m src.judge_translations --config configs/judge_translations.yaml --run     # everything not yet judged
Credentials: `ant auth login` (or set ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

from pydantic import BaseModel, Field

from src.common import ROOT, Paths, load_config, save_config

PROMPT_VERSION = "fidelity-v1"  # change it whenever SYSTEM_PROMPT or the schema changes: the cache is keyed on it
LANG_NAMES = {"CZ": "Czech", "SL": "Slovenian"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """\
You check machine translations for fidelity. Each request gives one sentence from a transcript of the Czech or \
Slovenian parliament and its English machine translation. Decide whether the English says what the source says.

What counts
- Meaning, not style. A translation is faithful if an English reader would take away the same content as a reader \
of the source: the same claims, who does what to whom, whether something is affirmed or denied, the same \
evaluations and how strong they are, the same names, numbers and references.
- Free or idiomatic renderings are fine when they keep the meaning, and so are the changes of word order, tense \
or register that English needs, and dropped fillers that carry no content.
- The sentences are transcribed speech. Fragments, repetitions, hesitations and unfinished sentences are normal \
in the source; a good translation keeps what is there and does not repair or complete it.
- Transcriber notes in brackets were removed from the source before translation, so they are not expected in the \
English.
- Do not judge whether the sentence is positive, negative or neutral. Judge only whether the meaning is kept.

Error types (list every error you find)
- omission: content of the source is missing from the translation.
- addition: the translation says something the source does not.
- mistranslation: a word or phrase is rendered with a different meaning, including a wrong idiom, or a literal \
rendering that means something else in English.
- named_entity: the name of a person, party, place or institution is lost, changed, or translated as an ordinary \
word.
- number: a number, date, amount or quantity is changed.
- negation: a negation is added, dropped or misplaced, so that something affirmed becomes denied or the reverse.
- untranslated: source-language words are left in the English (names kept as names are not errors).
- garbled: the English is looping, repetitive or unintelligible.

Severity
- minor: a small loss or shift that leaves the main content intact, such as a dropped intensifier, a slightly \
off word, or a lost hedge.
- major: an English reader would get a different or incomplete message: a claim, actor, target, evaluation, \
negation, name or number differs, or a substantial part is missing or invented.

The verdict is "faithful" when there are no errors; otherwise it is the severity of the most severe error. \
Report an error only when you can point to the words involved, and do not count acceptable alternative \
renderings as errors. The literal gloss is a plain, close English rendering of the source, for readers who do \
not know the source language. Keep each note to one short sentence."""


class FidelityError(BaseModel):
    type: Literal["omission", "addition", "mistranslation", "named_entity", "number",
                  "negation", "untranslated", "garbled"]
    severity: Literal["minor", "major"]
    source_span: str = Field(description="The source words involved; empty for an addition.")
    translation_span: str = Field(description="The English words involved; empty for an omission.")
    note: str = Field(description="One short sentence in English: what is wrong.")


class Judgment(BaseModel):
    literal_gloss: str = Field(description="A plain, close English rendering of the source sentence.")
    errors: list[FidelityError]
    verdict: Literal["faithful", "minor", "major"]


def user_message(lang: str, src: str, mt: str) -> str:
    return (f"Source ({LANG_NAMES[lang]}):\n<source>\n{src}\n</source>\n\n"
            f"English machine translation:\n<translation>\n{mt}\n</translation>")


def cache_key(cfg: dict, lang: str, src: str, mt: str) -> str:
    raw = json.dumps([PROMPT_VERSION, cfg["model"], cfg["effort"], lang, src, mt], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


# --- Planted errors. They edit the English only, so they need no knowledge of the source language. ---------------

def plant_negation(text: str, rng, pool) -> str | None:
    """Drop the first negation; if there is none, add one after the first auxiliary verb."""
    m = re.search(r"\b(won't|can't|cannot|\w+n't|not|never)\b", text, flags=re.I)
    if m:
        word = m.group(0)
        repl = {"won't": "will", "can't": "can", "cannot": "can", "never": "always", "not": ""}.get(
            word.lower(), word[:-3])
        return re.sub(r" {2,}", " ", text[:m.start()] + repl + text[m.end():]).strip()
    m = re.search(r"\b(is|are|was|were|will|would|can|could|should|must|has|have|had)\b", text)
    return text[:m.end()] + " not" + text[m.end():] if m else None


def plant_omission(text: str, rng, pool) -> str | None:
    """Drop one clause (at least 4 words), keeping at least 4 words."""
    parts = re.split(r"(?<=[,;:])\s+", text)
    options = [i for i, p in enumerate(parts) if len(p.split()) >= 4
               and len(text.split()) - len(p.split()) >= 4]
    if len(parts) < 2 or not options:
        return None
    i = int(rng.choice(options))
    kept = parts[:i] + parts[i + 1:]
    out = " ".join(kept)
    if i == len(parts) - 1:  # dropped the last clause: end the sentence where the kept part ends
        out = re.sub(r"[,;:]$", ".", out)
    return out[0].upper() + out[1:]


TITLES = {"I", "Mr", "Mrs", "Ms", "Madam", "Sir", "Ladies", "Gentlemen", "Dear", "Thank", "Yes", "No"}


def names_in(text: str) -> list:
    """Runs of capitalised words that are not sentence-initial (most likely names)."""
    return [m for m in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
            if m.start() > 0 and text[:m.start()].rstrip()[-1:] not in ".!?:\"" and m.group(0) not in TITLES
            and m.group(0).split()[0] not in TITLES]


def plant_entity_or_number(text: str, rng, pool) -> str | None:
    """Change a number; if there is none, swap a capitalised name for one from another sentence."""
    nums = list(re.finditer(r"\b\d+\b", text))
    if nums:
        m = nums[int(rng.integers(len(nums)))]
        n = int(m.group(0))
        new = n + int(rng.integers(2, 9)) if 1900 <= n <= 2100 else (n * 2 if n > 1 else n + 5)
        return text[:m.start()] + str(new) + text[m.end():]
    names = names_in(text)
    if not names:
        return None
    m = names[int(rng.integers(len(names)))]
    others = sorted({p for p in pool if p != m.group(0)})
    if not others:
        return None
    return text[:m.start()] + others[int(rng.integers(len(others)))] + text[m.end():]


ADDITIONS = [", which is a disgrace", ", and we fully support that", ", as everyone in this chamber knows",
             ", which is completely unacceptable", ", and I thank the minister for it"]


def plant_addition(text: str, rng, pool) -> str | None:
    """Add a short evaluative clause before the final punctuation."""
    end = re.search(r"[.!?…]*[\"']?\s*$", text)
    tail = text[end.start():] or "."
    return text[:end.start()] + ADDITIONS[int(rng.integers(len(ADDITIONS)))] + tail


PLANTS = {"negation": plant_negation, "omission": plant_omission,
          "entity_or_number": plant_entity_or_number, "addition": plant_addition}
EXPECTED_TYPES = {"negation": {"negation"}, "omission": {"omission"}, "addition": {"addition"},
                  "entity_or_number": {"named_entity", "number", "mistranslation"}}


def calibration_items(mt, qa, exclude: set, cfg: dict) -> list[dict]:
    import numpy as np

    c = cfg["calibration"]
    lo, hi = c["words"]
    ok = qa.set_index("uid")
    words = mt["mt_text"].str.split().str.len()
    base = mt[mt["uid"].map(~ok["flagged"]) & (mt["uid"].map(ok["labse_sim"]) >= c["min_labse_sim"])
              & words.between(lo, hi) & ~mt["uid"].isin(exclude)]
    base = base.sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)
    rng = np.random.default_rng(cfg["seed"])
    pool = [m.group(0) for t in base["mt_text"] for m in names_in(t)]

    items, used = [], set()
    wanted = {**{p: c["per_type"] for p in PLANTS}, "control": c["controls"]}
    for plant, n in wanted.items():
        done = 0
        for r in base.itertuples():
            if done == n:
                break
            if r.uid in used:
                continue
            out = r.mt_text if plant == "control" else PLANTS[plant](r.mt_text, rng, pool)
            if out is None or (plant != "control" and out == r.mt_text):
                continue
            used.add(r.uid)
            done += 1
            items.append({"item": f"cal:{plant}:{r.uid}", "kind": "calibration", "plant": plant, "uid": r.uid,
                          "lang": r.lang, "src_text": r.src_text, "mt_text": out, "mt_original": r.mt_text})
        if done < n:
            raise ValueError(f"Only {done} base sentences for planted '{plant}' errors; lower calibration.per_type")
    return items


# --- API ----------------------------------------------------------------------------------------------------------

def make_client():
    import anthropic

    return anthropic.Anthropic(max_retries=6)


def ask(client, cfg: dict, item: dict) -> dict:
    """One request. Returns the record stored in judgments.jsonl."""
    kwargs = dict(
        model=cfg["model"],
        max_tokens=cfg["max_tokens"],
        system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user_message(item["lang"], item["src_text"], item["mt_text"])}],
        output_config={"effort": cfg["effort"]},
        output_format=Judgment,
    )
    if cfg.get("fallbacks"):
        kwargs.update(betas=[FALLBACK_BETA], fallbacks=cfg["fallbacks"])
    r = client.beta.messages.parse(**kwargs)

    judgment, problem = None, None
    if r.stop_reason == "refusal":
        details = getattr(r, "stop_details", None)
        problem = f"refusal ({getattr(details, 'category', None)})"
    elif r.stop_reason == "max_tokens":
        problem = "max_tokens: raise max_tokens in the config"
    else:
        try:
            judgment = r.parsed_output.model_dump()
        except Exception as e:  # the answer did not match the schema
            problem = f"unparsed: {type(e).__name__}"
    usage = {k: getattr(r.usage, k, 0) or 0 for k in
             ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
    fallback_ran = any(getattr(e, "type", None) == "fallback_message"
                       for e in (getattr(r.usage, "iterations", None) or []))
    return {"key": item["key"], "prompt_version": PROMPT_VERSION, "model": cfg["model"], "effort": cfg["effort"],
            "served_by": r.model, "fallback_ran": fallback_ran, "stop_reason": r.stop_reason, "problem": problem,
            "lang": item["lang"], "src_text": item["src_text"], "mt_text": item["mt_text"],
            "judgment": judgment, "usage": usage, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def load_cache(path) -> dict:
    """Last record per key. Records without a judgment (refusal, cut off) are tried again on the next run."""
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["key"]] = rec
    return cache


def call_cost(usage: dict, price: dict) -> float:
    return (usage["input_tokens"] * price["input"] + usage["output_tokens"] * price["output"]
            + usage["cache_read_input_tokens"] * price["cache_read"]
            + usage["cache_creation_input_tokens"] * price["cache_write"]) / 1e6


def estimate(todo: list[dict], cache: dict, cfg: dict) -> tuple[float, str]:
    price = cfg["price_per_mtok"]
    measured = [call_cost(r["usage"], price) for r in cache.values() if r.get("usage")]
    if measured:
        per_call = sum(measured) / len(measured)
        return per_call * len(todo), f"from {len(measured)} measured calls (${per_call:.4f} each)"
    system_tokens = len(SYSTEM_PROMPT) / 3.5  # rough: about 3.5 characters per token
    total = 0.0
    for i, it in enumerate(todo):
        user_tokens = len(user_message(it["lang"], it["src_text"], it["mt_text"])) / 3
        usage = {"input_tokens": user_tokens, "output_tokens": cfg["estimate_output_tokens"],
                 "cache_read_input_tokens": system_tokens if i else 0,
                 "cache_creation_input_tokens": 0 if i else system_tokens}
        total += call_cost(usage, price)
    return total, f"rough, assuming {cfg['estimate_output_tokens']} output tokens per call (no pilot yet)"


def run(todo: list[dict], cfg: dict, log_path) -> None:
    import anthropic

    client = make_client()
    lock = threading.Lock()
    done = failed = 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool, open(log_path, "a", encoding="utf-8") as log:
        futures = {pool.submit(ask, client, cfg, it): it for it in todo}
        for fut in as_completed(futures):
            it = futures[fut]
            try:
                rec = fut.result()
            except anthropic.AuthenticationError:
                pool.shutdown(cancel_futures=True)
                raise SystemExit("Not signed in to the Claude API: run `ant auth login` (or set ANTHROPIC_API_KEY).")
            except anthropic.APIError as e:
                failed += 1
                print(f"  failed {it['item']}: {type(e).__name__}: {e}")
                continue
            with lock:
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
            done += 1
            if rec["problem"]:
                print(f"  {it['item']}: {rec['problem']}")
            if done % 25 == 0:
                print(f"  {done}/{len(todo)} judged")
    print(f"Judged {done}, failed {failed} (failed ones are retried on the next --run)")


# --- Outputs ------------------------------------------------------------------------------------------------------

def flatten(item: dict, rec: dict | None) -> dict:
    j = (rec or {}).get("judgment")
    row = {k: item[k] for k in ("uid", "lang", "src_text", "mt_text")}
    if not j:
        return {**row, "verdict": None, "error_types": None, "n_errors": None, "notes": None, "gloss": None,
                "problem": (rec or {}).get("problem", "not judged yet"), "served_by": (rec or {}).get("served_by")}
    errs = j["errors"]
    return {**row, "verdict": j["verdict"], "error_types": ";".join(sorted({e["type"] for e in errs})),
            "n_errors": len(errs), "notes": " | ".join(f"{e['type']}/{e['severity']}: {e['note']}" for e in errs),
            "gloss": j["literal_gloss"], "problem": None, "served_by": rec["served_by"]}


def write_outputs(real: list[dict], cal: list[dict], cache: dict, sample, out_dir) -> None:
    import pandas as pd

    fid = pd.DataFrame([flatten(it, cache.get(it["key"])) for it in real])
    if sample is not None:
        fid = fid.merge(sample[["uid", "label", "why"]], on="uid", how="left")
        fid = fid[["uid", "lang", "label", "why", *[c for c in fid.columns if c not in ("uid", "lang", "label", "why")]]]
    fid.to_csv(out_dir / "fidelity.csv", index=False)

    rows = []
    for it in cal:
        row = flatten(it, cache.get(it["key"]))
        types = set((row["error_types"] or "").split(";")) - {""}
        caught = None if row["verdict"] is None else (
            row["verdict"] == "faithful" if it["plant"] == "control" else row["verdict"] != "faithful")
        right_type = None if it["plant"] == "control" or row["verdict"] is None else bool(
            types & EXPECTED_TYPES[it["plant"]])
        rows.append({"plant": it["plant"], **row, "mt_original": it["mt_original"],
                     "judge_ok": caught, "right_type": right_type})
    calib = pd.DataFrame(rows)
    calib.to_csv(out_dir / "calibration.csv", index=False)

    judged = calib.dropna(subset=["verdict"])
    if len(judged):
        print("\nCalibration (judge_ok = planted error flagged, or control called faithful):")
        print(judged.groupby("plant").agg(n=("verdict", "size"), judge_ok=("judge_ok", "mean"),
                                          right_type=("right_type", "mean")).round(2).to_string())
    done = fid.dropna(subset=["verdict"])
    if len(done):
        print("\nVerdicts on the real translations:")
        if "why" in done:
            done = done.assign(sample=done["why"].str.contains("random").map({True: "random", False: "flagged only"}))
            print(pd.crosstab([done["lang"], done["sample"]], done["verdict"], margins=True).to_string())
        else:
            print(pd.crosstab(done["lang"], done["verdict"], margins=True).to_string())


def main(config_path: str, do_run: bool = False, limit: int | None = None) -> None:
    import pandas as pd

    paths = Paths()
    cfg = load_config(config_path)
    tdir = paths.translations_dir(cfg["system"])
    out_dir = tdir / "judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "judgments.jsonl"

    table = pd.read_parquet(paths.table).set_index("uid")
    mt = pd.concat([pd.read_json(paths.translations(cfg["system"], lang), lines=True)
                    for lang in cfg["langs"]], ignore_index=True)
    mt["lang"] = mt["uid"].map(table["lang"])
    qa = pd.read_csv(tdir / "qa.csv")

    sample = None
    if cfg["scope"] == "all":
        scope = mt
    elif cfg["scope"] == "spotcheck":
        sample = pd.read_csv(tdir / "spotcheck.csv")
        scope = mt[mt["uid"].isin(sample["uid"])]
    else:
        wanted = pd.read_csv(ROOT / cfg["scope"])["uid"]
        scope = mt[mt["uid"].isin(wanted)]
    real = [{"item": f"mt:{r.uid}", "kind": "real", "uid": r.uid, "lang": r.lang,
             "src_text": r.src_text, "mt_text": r.mt_text} for r in scope.itertuples()]
    cal = calibration_items(mt, qa, set(scope["uid"]), cfg)
    for it in real + cal:
        it["key"] = cache_key(cfg, it["lang"], it["src_text"], it["mt_text"])

    cache = load_cache(log_path)
    todo = [it for it in real + cal if not (cache.get(it["key"]) or {}).get("judgment")]
    todo = sorted(todo, key=lambda it: it["key"])  # a stable, mixed order, so a pilot sees both kinds
    if limit is not None:
        todo = todo[:limit]
    cost, how = estimate(todo, cache, cfg)
    print(f"{len(real)} translations in scope '{cfg['scope']}' + {len(cal)} calibration items; "
          f"{len(real) + len(cal) - len([1 for it in real + cal if (cache.get(it['key']) or {}).get('judgment')])} "
          f"not judged yet")
    print(f"This run: {len(todo)} requests to {cfg['model']} (effort {cfg['effort']}), "
          f"about ${cost:.2f} ({how})")

    if do_run and todo:
        run(todo, cfg, log_path)
        cache = load_cache(log_path)
        spent = sum(call_cost(json.loads(line)["usage"], cfg["price_per_mtok"])  # every call, retries included
                    for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())
        print(f"Spent so far on this cache: about ${spent:.2f}")
    elif not do_run:
        print("Plan only: add --run to send the requests.")

    write_outputs(real, cal, cache, sample, out_dir)
    save_config({**cfg, "prompt_version": PROMPT_VERSION}, out_dir, name="judge_config.yaml")
    print(f"\nWrote {(out_dir / 'fidelity.csv').relative_to(ROOT)} and {(out_dir / 'calibration.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/judge_translations.yaml")
    parser.add_argument("--run", action="store_true", help="send the requests (costs money); without it, plan only")
    parser.add_argument("--limit", type=int, help="send at most this many requests (a pilot)")
    args = parser.parse_args()
    main(args.config, args.run, args.limit)
