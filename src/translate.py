"""Machine-translate CZ/SL sentences to English (NLLB-600M; optional M2M-100 / OPUS-MT).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet
Writes: data/translations/<system>/<lang>.jsonl, plus config.yaml next to them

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
    tgt_id = tokenizer.convert_tokens_to_ids(cfg["tgt_code"])
    out: list[str | None] = [None] * len(texts)
    hit_limit: list[int] = []
    bs = cfg["batch_size"]
    for start in range(0, len(order), bs):
        idx = order[start:start + bs]
        batch = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            gen = model.generate(**batch, forced_bos_token_id=tgt_id, num_beams=cfg["num_beams"],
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

    device = get_device()
    dtype = getattr(torch, cfg["dtype"])
    print(f"Loading {cfg['model_id']}@{cfg['model_revision'][:7]} on {device} ({cfg['dtype']})")
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_id"], revision=cfg["model_revision"], dtype=dtype)
    model.to(device).eval()
    model.generation_config.max_length = None  # the checkpoint's max_length=200 is unused (max_new_tokens rules); avoids a warning per batch

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    versions = lib_versions()
    for lang, src_code in cfg["langs"].items():
        sub = table[(table["lang"] == lang) & ~table["note_only"]]
        if smoke:
            sub = sub.head(cfg["smoke_max_per_lang"])
        if sub.empty:
            raise ValueError(f"No sentences for lang={lang} in {paths.table.name}")
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["model_revision"], src_lang=src_code)
        first = tokenizer.convert_ids_to_tokens(tokenizer("x")["input_ids"][0])
        if first != src_code:  # NLLB marks the source language with a leading language token
            raise RuntimeError(f"Tokenizer did not prepend {src_code} (got {first}); check the transformers version.")

        skipped = int(((table["lang"] == lang) & table["note_only"]).sum())
        print(f"  {lang} ({src_code} -> {cfg['tgt_code']}): {len(sub)} sentences"
              + (f" ({skipped} note-only rows skipped)" if skipped else ""))
        t0 = time.perf_counter()
        texts = sub["sentence"].tolist()
        mt, hit_limit = translate(texts, model, tokenizer, cfg, device)
        print(f"    done in {time.perf_counter() - t0:.0f}s")
        if hit_limit:
            print(f"    WARNING: {len(hit_limit)} outputs hit max_new_tokens={cfg['max_new_tokens']}: "
                  f"{', '.join(sub['uid'].iloc[i] for i in hit_limit[:10])}")
        empty = [u for u, m in zip(sub["uid"], mt) if not m]
        if empty:
            raise RuntimeError(f"{len(empty)} empty translations, e.g. {empty[:5]}")

        rows = [{"uid": uid, "src_text": src, "mt_text": tgt, "system": cfg["system"],
                 "model_id": cfg["model_id"], "src_code": src_code, "tgt_code": cfg["tgt_code"],
                 "num_beams": cfg["num_beams"], "max_new_tokens": cfg["max_new_tokens"],
                 "lib_versions": versions, "created_at": created_at}
                for uid, src, tgt in zip(sub["uid"], texts, mt)]
        out = paths.translations(cfg["system"], lang)
        write_jsonl(rows, out)
        print(f"    wrote {out.relative_to(ROOT)}")

    save_config(cfg, paths.translations_dir(cfg["system"]))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
