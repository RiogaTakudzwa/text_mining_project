#!/usr/bin/env python3
"""Run the project pipeline, or part of it, in a fixed order.

Profiles
  reproduce  (default) Skip the GPU-heavy stages and use their committed outputs; recompute
             everything else. Runs on a CPU-only laptop.
  full       Every stage from scratch. Translation and XLM-R fine-tuning need a GPU in practice.
  smoke      Every stage on a tiny subset, writing to data/smoke/ and results/smoke/.
             Checks that the code runs end to end; the numbers mean nothing.

Examples
  python run_pipeline.py --list
  python run_pipeline.py                     # reproduce the reported results
  python run_pipeline.py --profile full
  python run_pipeline.py --only translate
  python run_pipeline.py --from embed
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Stage:
    name: str
    config: str
    owner: str
    heavy: bool = False  # GPU-heavy: skipped in the reproduce profile
    committed_outputs: tuple[str, ...] = field(default=())  # globs the reproduce profile relies on
    script: str = ""  # module in src/, when it differs from the stage name (one module, several stages)
    args: tuple[str, ...] = field(default=())  # extra command-line arguments, e.g. ("--lang", "SL")

    @property
    def module(self) -> str:
        return f"src.{self.script or self.name}"


STAGES = [
    Stage("data", "configs/data.yaml", "neural"),
    Stage("translate", "configs/translate_madlad3b.yaml", "neural", heavy=True,   # main MT system (D20)
          committed_outputs=("data/translations/madlad3b/*.jsonl",)),
    Stage("translate_nllb600m", "configs/translate_nllb.yaml", "neural", heavy=True, script="translate",
          committed_outputs=("data/translations/nllb600m/*.jsonl",)),             # second, weaker system (D20)
    Stage("translate_sk_bcs", "configs/translate_madlad3b_sk_bcs.yaml", "neural", heavy=True, script="translate",
          committed_outputs=("data/translations/madlad3b/SK.jsonl", "data/translations/madlad3b/BCS.jsonl")),  # D22
    Stage("check_translations", "configs/check_translations.yaml", "neural"),
    Stage("data_stats", "configs/data.yaml", "classical"),   # Table 1 and lengths for report Section 3
    Stage("preprocess", "configs/preprocess.yaml", "classical"),
    Stage("classify_sparse", "configs/sparse.yaml", "classical"),
    Stage("sparse_weighting", "configs/sparse_weighting.yaml", "neural"),   # binary BoW / TF / TF-IDF (D29)
    # static word vectors (D29): heavy because of the 7.7 GB download, not the GPU
    Stage("static_vectors", "configs/static.yaml", "neural", heavy=True),
    Stage("classify_static", "configs/static.yaml", "neural", heavy=True,
          committed_outputs=("results/predictions/static_aligned.csv", "results/metrics/static_aligned.csv")),
    Stage("classify_xlmr", "configs/xlmr.yaml", "neural", heavy=True,
          committed_outputs=("results/predictions/xlmr.csv", "results/embeddings/xlmr_oof/*.npz")),
    # D22: per-language models (the H1 headline), then the pooled translate-train variants
    *[Stage(f"classify_xlmr{tag}_{lang.lower()}", cfg, "neural", heavy=True, script="classify_xlmr",
            args=("--lang", lang), committed_outputs=(f"results/predictions/{name}-{lang.lower()}.csv",))
      for tag, cfg, name in (("", "configs/xlmr.yaml", "xlmr"), ("_tt", "configs/xlmr_tt_madlad3b.yaml", "xlmr-tt-madlad3b"))
      for lang in ("CZ", "SL")],
    Stage("classify_xlmr_tt", "configs/xlmr_tt_madlad3b.yaml", "neural", heavy=True, script="classify_xlmr",
          committed_outputs=("results/predictions/xlmr-tt-madlad3b.csv",)),
    Stage("classify_xlmr_tt_all", "configs/xlmr_tt_madlad3b_all.yaml", "neural", heavy=True, script="classify_xlmr",
          committed_outputs=("results/predictions/xlmr-tt-madlad3b-all.csv",)),
    Stage("xlmr_published", "configs/xlmr_published.yaml", "neural", heavy=True,   # published-baseline comparison (D28)
          committed_outputs=("results/metrics/xlmr_published.csv", "results/predictions/xlmr_published.csv")),
    Stage("label_changes", "configs/label_changes.yaml", "neural"),   # H1 error analysis input (D23)
    # a second training run of the per-language models, only the seed differs: the training-noise floor (6.1)
    *[Stage(f"classify_xlmr_seed100_{lang.lower()}", "configs/xlmr_seed100.yaml", "neural", heavy=True,
            script="classify_xlmr", args=("--lang", lang),
            committed_outputs=(f"results/predictions/xlmr-seed100-{lang.lower()}.csv",))
      for lang in ("CZ", "SL")],
    Stage("seed_noise", "configs/seed_noise.yaml", "neural"),
    Stage("embed", "configs/embed.yaml", "neural"),
    Stage("embed_sparse", "configs/embed_sparse.yaml", "classical"),
    Stage("cluster", "configs/cluster.yaml", "classical"),
    Stage("metrics_classification", "configs/metrics.yaml", "classical"),
    Stage("flag_sensitivity", "configs/metrics.yaml", "neural"),   # H1 without flagged translations (D16)
    Stage("metrics_clustering", "configs/metrics.yaml", "classical"),
    Stage("plot_clustering", "configs/metrics.yaml", "classical"),   # figures for 4.4 / 6.2 (D26)
]
BY_NAME = {s.name: s for s in STAGES}


def gpu_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def select(args: argparse.Namespace) -> list[Stage]:
    if args.only:
        return [BY_NAME[n] for n in args.only]
    start = [s.name for s in STAGES].index(args.from_) if args.from_ else 0
    return STAGES[start:]


def check_committed(stage: Stage) -> list[str]:
    return [g for g in stage.committed_outputs if not any(ROOT.glob(g))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=["reproduce", "full", "smoke"], default="reproduce")
    parser.add_argument("--only", nargs="+", choices=list(BY_NAME), help="Run just these stages.")
    parser.add_argument("--from", dest="from_", choices=list(BY_NAME), help="Start at this stage.")
    parser.add_argument("--allow-cpu", action="store_true", help="Run GPU-heavy stages without a GPU anyway.")
    parser.add_argument("--list", action="store_true", help="List the stages and exit.")
    args = parser.parse_args()

    if args.list:
        for s in STAGES:
            print(f"  {s.name:24} {s.owner:9} {'GPU-heavy' if s.heavy else ''}")
        return

    stages = select(args)
    smoke = args.profile == "smoke"
    plan: list[Stage] = []
    for s in stages:
        if s.heavy and args.profile == "reproduce" and not args.only:
            missing = check_committed(s)
            if missing:
                sys.exit(f"Stage '{s.name}' is skipped in the reproduce profile, but its committed outputs are missing: "
                         f"{', '.join(missing)}.\nRun it with --profile full (GPU) or --only {s.name}.")
            print(f"skip  {s.name:24} using committed outputs")
            continue
        plan.append(s)

    heavy = [s.name for s in plan if s.heavy]
    if heavy and not smoke and not args.allow_cpu and not gpu_available():
        sys.exit(f"No CUDA GPU found, and these stages are GPU-heavy: {', '.join(heavy)}.\n"
                 "Use the default reproduce profile, or pass --allow-cpu to run them anyway (this can take many hours).")

    for s in plan:
        if not (ROOT / s.config).exists():
            sys.exit(f"Missing config {s.config} for stage '{s.name}' (owner: {s.owner}).")

    timings = []
    for s in plan:
        cmd = [sys.executable, "-m", s.module, "--config", s.config, *s.args] + (["--smoke"] if smoke else [])
        print(f"\nrun   {s.name}  ({' '.join(cmd[1:])})", flush=True)
        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=ROOT)
        timings.append((s.name, time.perf_counter() - t0))
        if result.returncode != 0:
            sys.exit(f"\nStage '{s.name}' failed (exit code {result.returncode}). Fix it, then rerun with --from {s.name}.")

    print("\nDone.")
    for name, secs in timings:
        print(f"  {name:24} {secs:8.1f}s")


if __name__ == "__main__":
    main()
