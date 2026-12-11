"""Machine-translate CZ/SL sentences to English (NLLB-200, MADLAD-400, or a local LLM; D02, D12, D20).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet (and, with `uids:` in the config, a CSV of the uids to translate)
Writes: data/translations/<system>/<lang>.jsonl, plus config.yaml next to them

Three families, set by `family:` in the config:
  nllb    NLLB-200 (Hugging Face): the source language is a tokenizer code, English is forced as the first token
  madlad  MADLAD-400 (Hugging Face, T5): the target is a "<2en>" prefix on the source
  llm     a chat model served by LM Studio (`lms load <model>`), asked to translate one sentence at a time

One run translates every sentence of each language in the config (all splits: every sentence gets
an out-of-fold prediction, so every sentence needs a translation). It translates `sentence`, the text
with transcriber notes taken out, and skips note_only rows, which have no speech to translate (D14). Decoding is deterministic beam
search with no sampling, and batches are formed in a fixed order, so a rerun on the same machine
reproduces the files. Sources are never truncated: a sentence over max_source_tokens stops the run.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from src.common import ROOT, Paths, get_device, load_config, save_config


def lib_versions() -> dict:
    import tokenizers
    import torch
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__}


LLM_PROMPT = """\
Translate the following {lang} sentence into English. It comes from a transcript of a speech in the {lang} \
parliament and may be a fragment; translate it as it is, without completing or correcting it. Reply with the \
English translation only, with no notes, explanations or quotation marks."""
LANG_NAMES = {"CZ": "Czech", "SL": "Slovenian"}


def translate(texts: list[str], model, tokenizer, cfg: dict, device: str) -> tuple[list[str], list[int]]:
    """Translate texts in the given order. Returns the translations and the indices of any output
    that hit max_new_tokens (a truncated or degenerate translation, worth a manual look)."""
    import torch

    enc_lens = [len(ids) for ids in tokenizer(texts)["input_ids"]]
    too_long = [i for i, n in enumerate(enc_lens) if n > cfg["max_source_tokens"]]
    if too_long:
        raise ValueError(f"{len(too_long)} sentences exceed max_source_tokens={cfg['max_source_tokens']} "
                         f"(longest: {max(enc_lens)} tokens). Raise the limit or split them; never truncate silently.")

    # Longest first: similar lengths share a batch (less padding), and the order is fixed.
    order = sorted(range(len(texts)), key=lambda i: (-enc_lens[i], i))
    # NLLB: English is forced as the first generated token. MADLAD: the "<2en>" prefix already says so.
    forced = {"forced_bos_token_id": tokenizer.convert_tokens_to_ids(cfg["tgt_code"])} if cfg["family"] == "nllb" else {}
    out: list[str | None] = [None] * len(texts)
    hit_limit: list[int] = []
    bs = cfg["batch_size"]
    for start in range(0, len(order), bs):
        idx = order[start:start + bs]
        batch = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            gen = model.generate(**batch, **forced, num_beams=cfg["num_beams"],
                                 max_new_tokens=cfg["max_new_tokens"], do_sample=False)
        for row, i in zip(gen, idx):
            # A finished output contains EOS; one that ran out of tokens doesn't.
            if (row[1:] == tokenizer.eos_token_id).sum() == 0:
                hit_limit.append(i)
        for i, text in zip(idx, tokenizer.batch_decode(gen, skip_special_tokens=True)):
            out[i] = text.strip()
        print(f"    {min(start + bs, len(order))}/{len(order)}", end="\r", flush=True)
    print()
    return out, sorted(hit_limit)


def translate_llm(texts: list[str], lang: str, cfg: dict) -> tuple[list[str], list[int], str]:
    """Translate with a chat model served by LM Studio, one sentence per request, greedy (temperature 0).
    Returns the translations, the indices of any that ran out of tokens, and the model id the server reported."""
    import re

    import httpx

    client = httpx.Client(base_url=cfg["base_url"], timeout=cfg["timeout_s"])
    try:
        served = {m["id"] for m in client.get("/models").json()["data"]}
    except httpx.ConnectError:
        raise SystemExit(f"No server at {cfg['base_url']}. Start LM Studio's server and load the model:\n"
                         f"  lms server start\n  lms load {cfg['model_id']} --gpu max")
    if cfg["model_id"] not in served:
        raise SystemExit(f"LM Studio does not offer '{cfg['model_id']}'. It offers: {', '.join(sorted(served))}")

    out, hit_limit, served_by = [], [], None
    system = LLM_PROMPT.format(lang=LANG_NAMES[lang])
    for i, text in enumerate(texts):
        body = {"model": cfg["model_id"], "temperature": 0, "seed": cfg["seed"], "max_tokens": cfg["max_new_tokens"],
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
        if cfg.get("reasoning_effort"):  # "none": translate directly, without thinking first
            body["reasoning_effort"] = cfg["reasoning_effort"]
        r = client.post("/chat/completions", json=body)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        served_by = r.json().get("model")
        content = re.sub(r"(?s)<think>.*?</think>", "", choice["message"].get("content") or "").strip()
        if choice.get("finish_reason") == "length":
            hit_limit.append(i)
        out.append(content)
        print(f"    {i + 1}/{len(texts)}", end="\r", flush=True)
    print()
    return out, hit_limit, served_by


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)  # only a complete file ever replaces the committed one


def main(config_path: str, smoke: bool = False) -> None:
    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)

    import pandas as pd
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if not paths.table.exists():
        raise FileNotFoundError(f"{paths.table.relative_to(ROOT)} is missing: run the data stage first "
                                f"(python -m src.data --config configs/data.yaml{' --smoke' if smoke else ''}).")
    table = pd.read_parquet(paths.table)
    cfg.setdefault("family", "nllb")
    if cfg.get("uids"):  # a subset, e.g. the sample used to compare MT systems (D20)
        wanted = set(pd.read_csv(ROOT / cfg["uids"])["uid"])
        table = table[table["uid"].isin(wanted)]
        print(f"Subset: {len(table)} sentences listed in {cfg['uids']}")

    model = None
    if cfg["family"] in ("nllb", "madlad"):
        device = get_device()
        dtype = getattr(torch, cfg["dtype"])
        print(f"Loading {cfg['model_id']}@{cfg['model_revision'][:7]} on {device} ({cfg['dtype']})")
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_id"], revision=cfg["model_revision"], dtype=dtype)
        model.to(device).eval()
        model.generation_config.max_length = None  # the checkpoint's max_length is unused (max_new_tokens rules); avoids a warning per batch
    elif cfg["family"] != "llm":
        raise ValueError(f"Unknown family '{cfg['family']}' (nllb, madlad or llm)")

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    versions = lib_versions()
    for lang, src_code in cfg["langs"].items():
        sub = table[(table["lang"] == lang) & ~table["note_only"]]
        if smoke:
            sub = sub.head(cfg["smoke_max_per_lang"])
        if sub.empty:
            raise ValueError(f"No sentences for lang={lang} in {paths.table.name}")
        if cfg["family"] == "nllb":
            tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["model_revision"], src_lang=src_code)
            first = tokenizer.convert_ids_to_tokens(tokenizer("x")["input_ids"][0])
            if first != src_code:  # NLLB marks the source language with a leading language token
                raise RuntimeError(f"Tokenizer did not prepend {src_code} (got {first}); check the transformers version.")
        elif cfg["family"] == "madlad":
            tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["model_revision"])

        skipped = int(((table["lang"] == lang) & table["note_only"]).sum())
        print(f"  {lang} ({src_code} -> {cfg['tgt_code']}): {len(sub)} sentences"
              + (f" ({skipped} note-only rows skipped)" if skipped else ""))
        t0 = time.perf_counter()
        texts = sub["sentence"].tolist()
        served_by = None
        if cfg["family"] == "llm":
            mt, hit_limit, served_by = translate_llm(texts, lang, cfg)
        elif cfg["family"] == "madlad":  # the target language is a prefix on the source, not a forced token
            mt, hit_limit = translate([cfg["src_prefix"] + t for t in texts], model, tokenizer, cfg, device)
        else:
            mt, hit_limit = translate(texts, model, tokenizer, cfg, device)
        print(f"    done in {time.perf_counter() - t0:.0f}s")
        if hit_limit:
            print(f"    WARNING: {len(hit_limit)} outputs hit max_new_tokens={cfg['max_new_tokens']}: "
                  f"{', '.join(sub['uid'].iloc[i] for i in hit_limit[:10])}")
        empty = [u for u, m in zip(sub["uid"], mt) if not m]
        if empty:
            raise RuntimeError(f"{len(empty)} empty translations, e.g. {empty[:5]}")

        decoding = ({"temperature": 0, "seed": cfg["seed"], "reasoning_effort": cfg.get("reasoning_effort"),
                     "served_by": served_by} if cfg["family"] == "llm"
                    else {"num_beams": cfg["num_beams"]})
        rows = [{"uid": uid, "src_text": src, "mt_text": tgt, "system": cfg["system"], "family": cfg["family"],
                 "model_id": cfg["model_id"], "src_code": src_code, "tgt_code": cfg["tgt_code"],
                 **decoding, "max_new_tokens": cfg["max_new_tokens"],
                 "lib_versions": versions, "created_at": created_at}
                for uid, src, tgt in zip(sub["uid"], texts, mt)]
        out = paths.translations(cfg["system"], lang)
        write_jsonl(rows, out)
        print(f"    wrote {out.relative_to(ROOT)}")

    save_config(cfg, paths.translations_dir(cfg["system"]), name=cfg.get("config_name", "config.yaml"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
