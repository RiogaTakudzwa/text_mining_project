"""Shared statistics helpers: seeding, bootstrap confidence intervals, McNemar test.

Owner: Classical track (Giorgio), used by both tracks  (see docs/WORKPLAN.md)

Every resampling function takes an explicit seed, so a rerun gives the same intervals.
"""
from __future__ import annotations

import os
import random
from typing import Callable

import numpy as np


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bootstrap_ci(metric_fn: Callable[..., float], *arrays, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap over rows; returns (point, ci_low, ci_high).

    All arrays are resampled with the same row indices, so the pairing between them is kept
    (e.g. gold labels and predictions, or predictions on originals and on translations).
    The interval is the percentile interval of the resampled metric.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("bootstrap_ci: all arrays must have the same length")
    point = float(metric_fn(*arrays))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = metric_fn(*(a[idx] for a in arrays))
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return point, float(low), float(high)


def paired_bootstrap_diff(metric_fn: Callable[[np.ndarray, np.ndarray], float], y_true, pred_a, pred_b,
                          n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Difference metric(pred_b) - metric(pred_a) on the same sentences, with a paired bootstrap interval.

    Use it for "translation minus original" (pred_a = labels on originals, pred_b = labels on
    translations). If the interval excludes 0, the difference is unlikely to come from which
    test sentences happened to be drawn. It does not cover training noise (another seed).
    """
    def diff(t, a, b):
        return metric_fn(t, b) - metric_fn(t, a)

    return bootstrap_ci(diff, y_true, pred_a, pred_b, n_boot=n_boot, alpha=alpha, seed=seed)


def mcnemar_paired(correct_a, correct_b, exact: bool = True) -> tuple[float, float]:
    """McNemar test on paired correctness vectors; returns (statistic, p_value).

    b = rows where only A is right, c = rows where only B is right. The test asks whether b and c
    differ more than chance would allow, i.e. whether A and B are right equally often on the same rows.
    exact=True (default): exact binomial test on b out of b + c, statistic = min(b, c).
    exact=False: chi-square with continuity correction, statistic = (|b - c| - 1)^2 / (b + c).
    """
    from scipy.stats import binomtest, chi2

    a = np.asarray(correct_a, dtype=bool)
    bb = np.asarray(correct_b, dtype=bool)
    b = int(np.sum(a & ~bb))
    c = int(np.sum(~a & bb))
    if b + c == 0:
        return 0.0, 1.0
    if exact:
        return float(min(b, c)), float(binomtest(b, b + c, 0.5).pvalue)
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return float(stat), float(chi2.sf(stat, df=1))


def discordant_counts(correct_a, correct_b) -> tuple[int, int]:
    """(only A right, only B right): the two counts McNemar compares, for reporting next to p."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    return int(np.sum(a & ~b)), int(np.sum(~a & b))
