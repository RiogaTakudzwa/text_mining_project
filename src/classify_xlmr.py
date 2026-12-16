"""Fine-tune XLM-R-base once per fold; write out-of-fold predictions and embeddings (D15, D21).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet, data/folds/assignments.csv, data/translations/<system>/<lang>.jsonl
Writes: results/predictions/xlmr.csv (or <name>.csv, see translate-train below)          uid, lang, variant, fold, pred, p_neg, p_neu, p_pos (WORKPLAN §3)
        results/predictions/xlmr_training.csv  per fold and epoch: training loss and dev macro-F1
        results/predictions/xlmr_config.yaml
        results/embeddings/xlmr_oof/<lang>_<variant>.npz   uids (N,), X (N, 768) float16 (O8, D21)

For each fold k, one model is trained on fold k's `train` rows (every language mixed: CZ, SL, EN, SK, BCS), the
epoch with the best macro-F1 on fold k's `dev` rows is kept, and that model labels fold k's `test` rows. Every
evaluated sentence is in exactly one test fold, so each gets exactly one out-of-fold prediction (D15). Test rows are
predicted in their own language (`orig` for CZ/SL, `native` for EN) and, for CZ/SL, through each MT system in the
config (`mt-<system>`): the same model, the same sentence, only the text differs. That pairing is the H1 test.

The embedding of a sentence is the <s> vector of the last layer, the input to the classification head, from the
model of the fold where that sentence was held out. Only test rows are embedded, so no embedding comes from a
model that saw its sentence in training.

Translate-train (`translate_train: <system>` in the config, D22): the `train` and `dev` rows of `translate_train_langs`
(default CZ and SL; all four non-English languages for the all-English model) are given as their English translation
by that system; every other row, the order and the seeds stay the same, so only the text
differs from the standard run. The model then learns the CZ and SL labels from text that looks like what it is tested
on. Outputs are named after `name` (default `xlmr`): <name>.csv, <name>_training.csv, <name>_config.yaml and
results/embeddings/<name>_oof/.

Per-language (`--lang CZ|SL`, D22): train, pick the epoch and test on that language's rows only, so the label mix is
the same whether the model reads the original or the translation; combined with translate-train, only the language
of the text differs. One language is about a tenth of the pooled training set, so these models train for
`per_lang_epochs` (20, about 1,000 updates against the pooled model's 2,000) instead of `epochs`; dev still picks the
epoch. Outputs get the suffix `-<lang>`: <name>-sl.csv and so on.

Training is seeded (seed + fold), but GPU kernels are not bit-for-bit deterministic; the committed outputs are the
record (WORKPLAN §6).
"""
from __future__ import annotations

import copy
import math
import time

from src.common import LABELS, ROOT, Paths, get_device, load_config, save_config


def set_seed(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(n: int, size: int, shuffle: bool = False, generator=None):
    import torch

    order = torch.randperm(n, generator=generator).tolist() if shuffle else list(range(n))
    for start in range(0, n, size):
        yield order[start:start + size]


def forward(model, tokenizer, texts: list[str], cfg: dict, device: str):
    """Logits and <s> vectors for a batch of texts."""
    import torch

    enc = tokenizer(texts, padding=True, truncation=True, max_length=cfg["max_length"], return_tensors="pt").to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda" and cfg["bf16"]):
        hidden = model.base_model(**enc).last_hidden_state
        logits = model.classifier(hidden)  # the head reads hidden[:, 0], the <s> token
    return logits.float(), hidden[:, 0].float()


def predict(model, tokenizer, texts: list[str], cfg: dict, device: str):
    import numpy as np
    import torch

    model.eval()
    probs, embs = [], []
    with torch.inference_mode():
        for idx in batches(len(texts), cfg["eval_batch_size"]):
            logits, emb = forward(model, tokenizer, [texts[i] for i in idx], cfg, device)
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            embs.append(emb.cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


def train_fold(fold: int, train, dev, cfg: dict, device: str, smoke: bool):
    """Fine-tune one model; return it at the epoch with the best dev macro-F1, plus the per-epoch log."""
    import torch
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(cfg["seed"] + fold)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"], revision=cfg["revision"], num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)}).to(device)

    epochs = cfg["smoke"]["epochs"] if smoke else cfg["epochs"]
    max_steps = cfg["smoke"]["max_steps_per_epoch"] if smoke else None
    steps_per_epoch = math.ceil(len(train) / cfg["batch_size"])
    if max_steps:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    total = steps_per_epoch * epochs
    no_decay = ("bias", "LayerNorm.weight")
    params = [{"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
               "weight_decay": cfg["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    gen = torch.Generator().manual_seed(cfg["seed"] + fold)

    texts, labels = train["sentence"].tolist(), torch.tensor(train["label"].to_numpy(), dtype=torch.long)
    best_f1, best_epoch, best_state, log = -1.0, None, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, loss_sum, steps = time.perf_counter(), 0.0, 0
        for idx in batches(len(texts), cfg["batch_size"], shuffle=True, generator=gen):
            logits, _ = forward(model, tokenizer, [texts[i] for i in idx], cfg, device)
            loss = torch.nn.functional.cross_entropy(logits, labels[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            loss_sum, steps = loss_sum + loss.item(), steps + 1
            if max_steps and steps >= max_steps:
                break
        probs, _ = predict(model, tokenizer, dev["sentence"].tolist(), cfg, device)
        f1 = f1_score(dev["label"], probs.argmax(1), average="macro")
        secs = time.perf_counter() - t0
        log.append({"fold": fold, "epoch": epoch, "train_loss": round(loss_sum / steps, 4),
                    "dev_macro_f1": round(f1, 4), "seconds": round(secs, 1)})
        print(f"    fold {fold} epoch {epoch}: loss {loss_sum / steps:.4f}, dev macro-F1 {f1:.4f} ({secs:.0f}s)")
        if f1 > best_f1:  # strictly better: on a tie the earlier epoch is kept
            best_f1, best_epoch = f1, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    for row in log:
        row["kept"] = row["epoch"] == best_epoch
    return model, tokenizer, log


def main(config_path: str, smoke: bool = False, lang: str | None = None) -> None:
    paths = Paths(smoke=smoke)  # all file locations come from here; smoke mode uses a tiny subset
    cfg = load_config(config_path)
    if lang:  # per-language model (D22): one language's rows only
        if lang not in cfg["translated_langs"]:
            raise ValueError(f"--lang must be one of {cfg['translated_langs']}")
        cfg = {**cfg, "only_lang": lang, "name": f"{cfg.get('name', 'xlmr')}-{lang.lower()}",
               "variants": {lang: cfg["variants"][lang]}, "epochs": cfg["per_lang_epochs"]}

    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import f1_score

    table = pd.read_parquet(paths.table).set_index("uid")
    folds = pd.read_csv(paths.folds).join(table[["lang", "sentence", "label"]], on="uid")
    if cfg.get("only_lang"):
        folds = folds[folds["lang"] == cfg["only_lang"]]
    name, tt = cfg.get("name", "xlmr"), cfg.get("translate_train")
    tt_langs = cfg.get("translate_train_langs", cfg["translated_langs"]) if tt else []
    if cfg.get("only_lang"):
        tt_langs = [la for la in tt_langs if la == cfg["only_lang"]]
    mt = {(system, lang): pd.read_json(paths.translations_to_read(system, lang), lines=True).set_index("uid")["mt_text"]
          for system in cfg["mt_systems"] for lang in cfg["translated_langs"]}
    mt |= {(tt, lang): pd.read_json(paths.translations_to_read(tt, lang), lines=True).set_index("uid")["mt_text"]
           for lang in tt_langs if (tt, lang) not in mt}
    if tt:  # translate-train: train and dev rows of tt_langs read as their translation (D22)
        swap = folds["lang"].isin(tt_langs) & folds["role"].isin(["train", "dev"])
        new = pd.Series([mt[(tt, lang)].get(uid) for uid, lang in zip(folds.loc[swap, "uid"], folds.loc[swap, "lang"])],
                        index=folds.index[swap], dtype=object)
        if new.isna().any() and not smoke:
            raise ValueError(f"{tt} lacks translations for {int(new.isna().sum())} train/dev rows")
        new = new.fillna(folds.loc[swap, "sentence"])  # smoke only: untranslated rows keep their text
        folds.loc[swap, "sentence"] = new
        print(f"Translate-train: {int(swap.sum())} train/dev rows of {', '.join(tt_langs)} (all folds) read as {tt} translations")

    device = get_device()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False  # bf16 autocast is the only reduced precision
    print(f"{name}: {cfg['model']}@{cfg['revision'][:7]} on {device}; MT systems: {', '.join(cfg['mt_systems'])}")

    preds, emb_parts, logs = [], [], []
    for fold in sorted(folds["fold"].unique()):
        part = folds[folds["fold"] == fold]
        train, dev, test = (part[part["role"] == r] for r in ("train", "dev", "test"))
        print(f"  fold {fold}: train {len(train)}, dev {len(dev)}, test {len(test)}")
        model, tokenizer, log = train_fold(int(fold), train, dev, cfg, device, smoke)
        logs += log

        jobs = []  # (lang, variant, uids, texts)
        for lang, variant in cfg["variants"].items():
            t = test[test["lang"] == lang]
            jobs.append((lang, variant, t["uid"].tolist(), t["sentence"].tolist()))
            if lang in cfg["translated_langs"]:
                for system in cfg["mt_systems"]:
                    s = mt[(system, lang)]
                    have = [u for u in t["uid"] if u in s.index]
                    if len(have) < len(t) and not smoke:  # smoke runs translate only a few sentences
                        raise ValueError(f"{system}/{lang}.jsonl lacks {len(t) - len(have)} test sentences of fold {fold}")
                    jobs.append((lang, f"mt-{system}", have, s.loc[have].tolist()))
        for lang, variant, uids, texts in jobs:
            if not uids:
                continue
            probs, emb = predict(model, tokenizer, texts, cfg, device)
            preds.append(pd.DataFrame({"uid": uids, "lang": lang, "variant": variant, "fold": int(fold),
                                       "pred": probs.argmax(1), "p_neg": probs[:, 0], "p_neu": probs[:, 1],
                                       "p_pos": probs[:, 2]}))
            emb_parts.append((lang, variant, np.asarray(uids), emb))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    pred = pd.concat(preds, ignore_index=True).sort_values(["lang", "variant", "uid"], ignore_index=True)
    if pred.duplicated(["uid", "variant"]).any():
        raise RuntimeError("A sentence was predicted twice in the same variant: the folds overlap")
    out = paths.predictions(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.round({"p_neg": 5, "p_neu": 5, "p_pos": 5}).to_csv(out, index=False)
    pd.DataFrame(logs).to_csv(out.with_name(f"{name}_training.csv"), index=False)
    save_config({**cfg, "device": device, "torch": str(torch.__version__)}, out.parent, name=f"{name}_config.yaml")

    for lang, variant in sorted({(la, va) for la, va, _, _ in emb_parts}):
        parts = [(u, X) for la, va, u, X in emb_parts if (la, va) == (lang, variant)]
        uids = np.concatenate([u for u, _ in parts])
        X = np.concatenate([X for _, X in parts])
        order = np.argsort(uids, kind="stable")  # sorted by uid, like the LaBSE files
        path = paths.embeddings(f"{name}_oof", lang, variant)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, uids=uids[order], X=X[order].astype(np.float16))

    scored = pred.join(table["label"], on="uid")
    summary = scored.groupby(["lang", "variant"]).apply(
        lambda g: pd.Series({"n": len(g), "macro_f1": f1_score(g["label"], g["pred"], average="macro")}),
        include_groups=False)
    print("\nOut-of-fold macro-F1 (a first look; metrics_classification.py does the analysis):")
    print(summary.round(4).to_string())
    print(f"\nWrote {out.relative_to(ROOT)}, {name}_training.csv and results/embeddings/{name}_oof/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    parser.add_argument("--lang", help="per-language model: train and test on this language only (D22)")
    args = parser.parse_args()
    main(args.config, args.smoke, args.lang)
