"""Compute LaBSE sentence embeddings for originals, translations and native EN.

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet, data/folds/assignments.csv, data/translations/<system>/<lang>.jsonl
Writes: results/embeddings/labse/<lang>_<variant>.npz  (arrays `uids` (N,) and `X` (N, 768), float32, L2-normalised)
        results/embeddings/labse/config.yaml

Embeds every evaluated sentence: the ones that are in a test fold (D15), so note-only rows, addtest rows and the
other languages are left out. Variants (WORKPLAN §3): `orig` for CZ/SL in their own language, `native` for the
ParlaSent EN control, and `mt-<system>` for each MT system in the config. A translation file has the same uids, in
the same order, as the original it translates, so row i of CZ_orig.npz and row i of CZ_mt-<system>.npz are the
same sentence (in smoke mode, translations cover only the few sentences the smoke run translated). Not committed: it regenerates on CPU in about 2 minutes (`TMS_DEVICE=cpu` to force the CPU).
"""
from __future__ import annotations

import time

from src.common import ROOT, Paths, get_device, load_config, save_config


def encode(model, texts: list[str], batch_size: int):
    import numpy as np

    X = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
                     convert_to_numpy=True)
    return X.astype(np.float32)


def main(config_path: str, smoke: bool = False) -> None:
    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)

    import numpy as np
    import pandas as pd
    from sentence_transformers import SentenceTransformer

    table = pd.read_parquet(paths.table).set_index("uid")
    folds = pd.read_csv(paths.folds)
    evaluated = folds.loc[folds["role"] == "test", "uid"]
    if evaluated.duplicated().any():
        raise ValueError(f"{paths.folds.name}: a uid is in more than one test fold")

    device = get_device()
    print(f"Loading {cfg['model']}@{cfg['revision'][:7]} on {device}")
    model = SentenceTransformer(cfg["model"], revision=cfg["revision"], device=device)
    out_dir = paths.results / "embeddings" / cfg["space"]

    jobs = []  # (lang, variant, uids, texts)
    for lang, variant in cfg["originals"].items():
        uids = sorted(set(evaluated) & set(table.index[table["lang"] == lang]))
        if not uids:
            raise ValueError(f"No evaluated sentences for {lang}")
        jobs.append((lang, variant, uids, table.loc[uids, "sentence"].tolist()))
        if lang not in cfg["translated_langs"]:
            continue
        for system in cfg["mt_systems"]:
            mt = pd.read_json(paths.translations_to_read(system, lang), lines=True).set_index("uid")
            have = [u for u in uids if u in mt.index]
            if len(have) < len(uids) and not smoke:  # smoke runs translate only a few sentences per language
                missing = sorted(set(uids) - set(have))
                raise ValueError(f"{system}/{lang}.jsonl lacks {len(missing)} evaluated sentences, e.g. "
                                 f"{missing[:3]}. Is it a subset (uids: in its translate config)?")
            jobs.append((lang, f"mt-{system}", have, mt.loc[have, "mt_text"].tolist()))

    for lang, variant, uids, texts in jobs:
        t0 = time.perf_counter()
        X = encode(model, texts, cfg["batch_size"])
        path = paths.embeddings(cfg["space"], lang, variant)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, uids=np.array(uids), X=X)
        print(f"  {lang}_{variant}: {X.shape[0]} x {X.shape[1]} in {time.perf_counter() - t0:.0f}s "
              f"-> {path.relative_to(ROOT)}")

    save_config({**cfg, "device": device}, out_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    args = parser.parse_args()
    main(args.config, args.smoke)
