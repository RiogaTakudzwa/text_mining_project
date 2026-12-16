"""XLM-R-base as in the ParlaSent paper, to compare our fine-tuning with a published result (O4, D28).

Owner: Neural track (Takudzwa)  (see docs/WORKPLAN.md)
Reads:  data/processed/parlasent.parquet
Writes: results/predictions/xlmr_published.csv          setup, test_set, uid, lang, seed, gold6, score
        results/predictions/xlmr_published_config.yaml
        results/metrics/xlmr_published.csv              setup, test_set, seed, metric, value (seed -1 = mean of seeds)

Mochtak, Rupnik & Ljubešić (2023) treat sentiment as regression on the six-level label (0 = Negative, 1 = mixed
negative, 2 = neutral leaning negative, 3 = neutral leaning positive, 4 = mixed positive, 5 = Positive) and report R² and
MAE, averaged over five runs. Their Table 3 has XLM-R-base trained on all 13,000 sentences of the five subsets and tested
on the two additional test sets; that is the `replication` setup here. `official_split` trains on ParlaSent's train
splits only and tests on each subset's 366-sentence test split, which the paper reports only for a larger model.

Besides R² and MAE, the score is mapped to three classes as on the released model's card (round, clip to 0-5, then
0-1 Negative, 2-3 Neutral, 4-5 Positive), for a macro-F1 next to our cross-validated numbers. These models are trained on
sentences that are in our test folds, so their predictions never enter the H1 analysis.

Not a fold-based stage and not part of the H1 experiment; GPU-heavy (about 5 min per run on an RTX 5060 Ti).
"""
from __future__ import annotations

import math
import time

from src.classify_xlmr import batches, forward, set_seed
from src.common import ROOT, Paths, get_device, load_config, save_config

LEVELS = ["Negative", "M_Negative", "N_Neutral", "P_Neutral", "M_Positive", "Positive"]


def to3(score):
    """Six-level score -> 0 Negative, 1 Neutral, 2 Positive (the released model card's recipe)."""
    import numpy as np

    return (np.clip(np.round(score), 0, 5) // 2).astype(int)


def select(table, spec: dict):
    return table[table["lang"].isin(spec["langs"]) & table["orig_split"].isin(spec["splits"])]


def train(train_df, cfg: dict, seed: int, device: str, smoke: bool):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"], revision=cfg["revision"], num_labels=1, problem_type="regression").to(device)

    epochs = cfg["smoke"]["epochs"] if smoke else cfg["epochs"]
    max_steps = cfg["smoke"]["max_steps_per_epoch"] if smoke else None
    steps_per_epoch = math.ceil(len(train_df) / cfg["batch_size"])
    if max_steps:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    total = steps_per_epoch * epochs
    no_decay = ("bias", "LayerNorm.weight")
    params = [{"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
               "weight_decay": cfg["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    gen = torch.Generator().manual_seed(seed)

    texts = train_df[cfg["text_column"]].tolist()
    target = torch.tensor(train_df["gold6"].to_numpy(), dtype=torch.float32)
    for epoch in range(1, epochs + 1):
        model.train()
        t0, loss_sum, steps = time.perf_counter(), 0.0, 0
        for idx in batches(len(texts), cfg["batch_size"], shuffle=True, generator=gen):
            out, _ = forward(model, tokenizer, [texts[i] for i in idx], cfg, device)
            loss = torch.nn.functional.mse_loss(out.squeeze(-1), target[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            loss_sum, steps = loss_sum + loss.item(), steps + 1
            if max_steps and steps >= max_steps:
                break
        print(f"    seed {seed} epoch {epoch}: MSE {loss_sum / steps:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return model, tokenizer


def score(model, tokenizer, texts: list[str], cfg: dict, device: str):
    import numpy as np
    import torch

    model.eval()
    out = []
    with torch.inference_mode():
        for idx in batches(len(texts), cfg["eval_batch_size"]):
            s, _ = forward(model, tokenizer, [texts[i] for i in idx], cfg, device)
            out.append(s.squeeze(-1).cpu().numpy())
    return np.concatenate(out)


def metrics(gold6, pred) -> dict:
    from sklearn.metrics import f1_score, mean_absolute_error, r2_score

    return {"r2": r2_score(gold6, pred), "mae": mean_absolute_error(gold6, pred),
            "macro_f1_3class": f1_score(to3(gold6), to3(pred), average="macro")}


def main(config_path: str, smoke: bool = False, only: str | None = None) -> None:
    import pandas as pd

    paths = Paths(smoke=smoke)
    cfg = load_config(config_path)
    device = get_device()
    table = pd.read_parquet(paths.table)
    table["gold6"] = table["label6"].map({lab: i for i, lab in enumerate(LEVELS)})
    if table["gold6"].isna().any():
        raise ValueError(f"unknown six-level labels: {sorted(set(table.loc[table['gold6'].isna(), 'label6']))}")
    seeds = cfg["smoke"]["seeds"] if smoke else cfg["seeds"]

    preds, rows = [], []
    for setup, spec in cfg["setups"].items():
        if only and setup != only:
            continue
        train_df = select(table, spec["train"]).sort_values("uid").reset_index(drop=True)
        tests = {name: table[(table["lang"] == t["lang"]) & (table["orig_split"] == t["split"])].sort_values("uid")
                 for name, t in spec["test"].items()}
        overlap = set(train_df["uid"]) & set().union(*(set(d["uid"]) for d in tests.values()))
        if overlap:
            raise ValueError(f"{setup}: {len(overlap)} test sentences are also training sentences")
        print(f"{setup}: train {len(train_df)}, test " + ", ".join(f"{k} {len(v)}" for k, v in tests.items()), flush=True)
        for seed in seeds:
            t0 = time.perf_counter()
            model, tokenizer = train(train_df, cfg, seed, device, smoke)
            for name, d in tests.items():
                s = score(model, tokenizer, d[cfg["text_column"]].tolist(), cfg, device)
                preds.append(pd.DataFrame({"setup": setup, "test_set": name, "uid": d["uid"].to_numpy(),
                                           "lang": d["lang"].to_numpy(), "seed": seed,
                                           "gold6": d["gold6"].to_numpy(), "score": s.round(4)}))
                m = metrics(d["gold6"].to_numpy(), s)
                rows += [{"setup": setup, "test_set": name, "seed": seed, "metric": k, "value": v} for k, v in m.items()]
                print(f"    {name:12} R2 {m['r2']:.3f}  MAE {m['mae']:.3f}  3-class macro-F1 {m['macro_f1_3class']:.3f}")
            print(f"  seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)
            del model

    runs = pd.DataFrame(rows)
    summary = (runs.groupby(["setup", "test_set", "metric"])["value"].agg(["mean", "std"]).reset_index()
               .melt(id_vars=["setup", "test_set", "metric"], var_name="stat", value_name="value"))
    summary["seed"] = -1
    summary["metric"] = summary["metric"] + summary["stat"].map({"mean": "", "std": "_sd"})
    out = pd.concat([runs, summary.drop(columns="stat")], ignore_index=True)
    out_path = paths.metrics("xlmr_published")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    pred_path = paths.predictions("xlmr_published")
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(preds, ignore_index=True).to_csv(pred_path, index=False)
    save_config({**cfg, "device": device}, pred_path.parent, "xlmr_published_config.yaml")
    print(summary.pivot_table(index=["setup", "test_set"], columns="metric", values="value").round(3).to_string())
    print(f"-> {out_path.relative_to(ROOT)}, {pred_path.relative_to(ROOT)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/xlmr_published.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, writes under */smoke/")
    parser.add_argument("--only", help="run one setup: replication or official_split")
    args = parser.parse_args()
    main(args.config, args.smoke, args.only)
