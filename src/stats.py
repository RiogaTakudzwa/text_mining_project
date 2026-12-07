"""Shared statistics helpers: seeding, bootstrap confidence intervals, McNemar test.

Owner: Classical track (Giorgio), used by both tracks  (see docs/WORKPLAN.md)
"""


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (if installed)."""
    raise NotImplementedError


def bootstrap_ci(metric_fn, *arrays, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Paired bootstrap over rows; returns (point, ci_low, ci_high)."""
    raise NotImplementedError


def mcnemar_paired(correct_a, correct_b):
    """McNemar test on paired correctness vectors; returns (statistic, p_value)."""
    raise NotImplementedError
