"""Money-based ranking metrics, calibration and list stability."""

from __future__ import annotations

import math

import numpy as np

from retention.ml import FloatArray, IntArray


def top_k_index(score: FloatArray, frac: float) -> IntArray:
    """Return indices of the top ``ceil(frac * n)`` scores; ties broken by position (stable)."""
    if not 0.0 < frac <= 1.0:
        msg = f"frac must be in (0, 1], got {frac}"
        raise ValueError(msg)
    k = math.ceil(frac * score.size)
    order = np.argsort(-score, kind="stable")
    return np.asarray(order[:k], dtype=np.int64)


def capture_at_k(lost_value: FloatArray, score: FloatArray, frac: float) -> float:
    """Share of all lost value held by the top ``frac`` of customers ranked by ``score``.

    ``lost_value`` is a customer's value if they were lost and 0 otherwise. Returns 0 when
    nothing was lost.
    """
    total = float(lost_value.sum())
    if total <= 0.0:
        return 0.0
    return float(lost_value[top_k_index(score, frac)].sum()) / total


def brier(y: IntArray, p: FloatArray) -> float:
    """Mean squared error of probabilities."""
    return float(np.mean((p - y) ** 2))


def ece(y: IntArray, p: FloatArray, bins: int) -> float:
    """Compute expected calibration error over equal-count bins of predicted probability."""
    if y.size == 0:
        return 0.0
    order = np.argsort(p, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, bins):
        if chunk.size:
            total += chunk.size * abs(float(p[chunk].mean()) - float(y[chunk].mean()))
    return total / y.size


def jaccard(a: set[int], b: set[int]) -> float:
    """Overlap of two sets; 1.0 when both are empty."""
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def share_kept(earlier: set[int], later: set[int]) -> float:
    """Share of the earlier list that is still on the later one; 1.0 when it was empty.

    Not the same as :func:`jaccard`, which divides by the union and so reads much lower: two
    lists of 100 that share 40 customers keep 40% but have a Jaccard overlap of 25%.
    """
    return 1.0 if not earlier else len(earlier & later) / len(earlier)


def paired_bootstrap_ci(
    lost_value: FloatArray,
    score_a: FloatArray,
    score_b: FloatArray,
    frac: float,
    n_boot: int,
    seed: int,
    level: float = 0.95,
) -> tuple[float, float]:
    """Confidence interval for capture_at_k(a) - capture_at_k(b), resampling customers.

    Both rankings are evaluated on the same resample each time, so the interval reflects the
    difference between models rather than the noise of each one.
    """
    rng = np.random.default_rng(seed)
    n = lost_value.size
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = capture_at_k(lost_value[idx], score_a[idx], frac) - capture_at_k(
            lost_value[idx], score_b[idx], frac
        )
    tail = (1.0 - level) / 2.0
    return float(np.quantile(diffs, tail)), float(np.quantile(diffs, 1.0 - tail))
