import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from retention.eval.metrics import (
    brier,
    capture_at_k,
    ece,
    jaccard,
    paired_bootstrap_ci,
    share_kept,
    top_k_index,
)


def test_capture_hand_computed() -> None:
    lost = np.array([0.0, 50.0, 30.0, 20.0, 0.0])
    score = np.array([5.0, 4.0, 1.0, 3.0, 2.0])
    # top 40% = 2 customers: indices 0 (lost 0) and 1 (lost 50) -> 50 / 100
    assert capture_at_k(lost, score, 0.4) == pytest.approx(0.5)
    assert capture_at_k(lost, score, 1.0) == pytest.approx(1.0)
    assert capture_at_k(np.zeros(3), score[:3], 0.5) == 0.0


def test_top_k_rounds_up_and_breaks_ties_stably() -> None:
    assert top_k_index(np.array([1.0, 1.0, 1.0]), 0.5).tolist() == [0, 1]
    with pytest.raises(ValueError, match="frac"):
        top_k_index(np.array([1.0]), 0.0)


@settings(max_examples=60)
@given(
    lost=arrays(np.float64, 30, elements=st.floats(0, 1e4)),
    score=arrays(np.float64, 30, elements=st.floats(-1e3, 1e3)),
)
def test_capture_is_bounded_and_never_falls_as_k_grows(lost: np.ndarray, score: np.ndarray) -> None:
    caps = [capture_at_k(lost, score, f) for f in (0.1, 0.2, 0.5, 1.0)]
    assert all(0.0 <= c <= 1.0 + 1e-12 for c in caps)
    assert all(b >= a - 1e-12 for a, b in itertools.pairwise(caps))


def test_brier_and_ece() -> None:
    y = np.array([0, 1, 0, 1])
    assert brier(y, y.astype(float)) == 0.0
    assert brier(y, np.full(4, 0.5)) == pytest.approx(0.25)
    assert ece(y, np.full(4, 0.5), bins=2) == pytest.approx(0.0)
    assert ece(y, np.array([1.0, 0.0, 1.0, 0.0]), bins=2) == pytest.approx(1.0)
    assert ece(np.array([], dtype=np.int64), np.array([]), bins=5) == 0.0


def test_share_kept_is_not_jaccard() -> None:
    earlier, later = set(range(100)), set(range(60, 160))  # 40 customers in common
    assert share_kept(earlier, later) == pytest.approx(0.40)
    assert jaccard(earlier, later) == pytest.approx(0.25)
    assert share_kept(set(), {1}) == 1.0


def test_jaccard() -> None:
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0


def test_paired_bootstrap_ci_brackets_a_clear_gain_and_a_tie() -> None:
    rng = np.random.default_rng(0)
    lost = rng.exponential(100, 500) * (rng.random(500) < 0.4)
    perfect, noise = lost.copy(), rng.random(500)
    lo, hi = paired_bootstrap_ci(lost, perfect, noise, 0.1, 200, seed=1)
    assert 0 < lo <= hi
    lo, hi = paired_bootstrap_ci(lost, noise, noise, 0.1, 50, seed=1)
    assert lo == hi == 0.0
