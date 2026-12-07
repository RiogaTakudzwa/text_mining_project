"""Shared constants, file paths and device selection.

Every stage gets its file locations from `Paths`, so the data contracts in docs/WORKPLAN.md §3
are defined in one place. In smoke mode the same paths point under data/smoke/ and results/smoke/,
so a smoke run never overwrites real results.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LABELS = ["Negative", "Neutral", "Positive"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}


@dataclass(frozen=True)
class Paths:
    smoke: bool = False

    @property
    def data(self) -> Path:
        return ROOT / "data" / "smoke" if self.smoke else ROOT / "data"

    @property
    def results(self) -> Path:
        return ROOT / "results" / "smoke" if self.smoke else ROOT / "results"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def table(self) -> Path:
        return self.data / "processed" / "parlasent.parquet"

    @property
    def folds(self) -> Path:
        return self.data / "folds" / "assignments.csv"

    def translations(self, system: str, lang: str) -> Path:
        return self.data / "translations" / system / f"{lang}.jsonl"

    def predictions(self, model: str) -> Path:
        return self.results / "predictions" / f"{model}.csv"

    def embeddings(self, space: str, lang: str, variant: str) -> Path:
        return self.results / "embeddings" / space / f"{lang}_{variant}.npz"

    def clusters(self, space: str, algo: str) -> Path:
        return self.results / "clusters" / f"{space}_{algo}.csv"

    def metrics(self, name: str) -> Path:
        return self.results / "metrics" / f"{name}.csv"

    @property
    def figures(self) -> Path:
        return self.results / "figures"


def get_device() -> str:
    """Pick 'cuda', 'mps' or 'cpu'. Override with the TMS_DEVICE environment variable."""
    forced = os.environ.get("TMS_DEVICE")
    if forced:
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
