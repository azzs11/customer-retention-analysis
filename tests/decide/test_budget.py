import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from retention.decide.budget import (
    evaluate_policies,
    expected_net_value,
    net_value_curve,
    plan_contacts,
    realised_net_value,
    top_k_active_by_probability,
    top_k_by_probability,
)

P = np.array([0.9, 0.2, 0.5, 0.8])
V = np.array([0.0, 1000.0, 400.0, 100.0])


def test_expected_net_value_by_hand() -> None:
    assert expected_net_value(P, V, 0.1, 5.0).tolist() == pytest.approx([-5.0, 15.0, 15.0, 3.0])


def test_plan_stops_when_contacts_lose_money_and_respects_the_cap() -> None:
    assert plan_contacts(P, V, 0.1, 5.0, max_contacts=10).tolist() == [1, 2, 3]
    assert plan_contacts(P, V, 0.1, 5.0, max_contacts=2).tolist() == [1, 2]
    assert plan_contacts(P, V, 0.01, 5.0, max_contacts=10).size == 0


def test_naive_policies() -> None:
    assert top_k_by_probability(P, 2).tolist() == [0, 3]  # customer 0 has nothing at risk
    assert top_k_active_by_probability(P, V, 2).tolist() == [3, 2]


@settings(max_examples=40)
@given(
    p=arrays(np.float64, 7, elements=st.floats(0, 1)),
    v=arrays(np.float64, 7, elements=st.floats(0, 5000)),
    cap=st.integers(0, 7),
    s=st.floats(0.01, 0.5),
)
def test_plan_is_optimal_against_brute_force(
    p: np.ndarray, v: np.ndarray, cap: int, s: float
) -> None:
    gain = expected_net_value(p, v, s, 5.0)
    best = max(
        (sum(gain[list(c)]) for r in range(cap + 1) for c in itertools.combinations(range(7), r)),
        default=0.0,
    )
    assert gain[plan_contacts(p, v, s, 5.0, cap)].sum() == pytest.approx(best, abs=1e-6)


def test_realised_value_and_grid() -> None:
    lost = np.array([0.0, 1000.0, 0.0, 100.0])
    assert realised_net_value(lost, np.array([1, 3]), 0.2, 5.0) == pytest.approx(210.0)
    grid = evaluate_policies(P, V, lost, [0.1, 0.2], [0.5], 5.0)
    assert len(grid) == 2
    assert {"plan_net_value", "top_k_net_value", "top_k_active_net_value"} <= set(grid[0])


def test_curve_is_cumulative() -> None:
    curve = net_value_curve(P, V, 0.1, 5.0, points=4)
    assert [c["contacts"] for c in curve] == [1, 2, 3, 4]
    assert curve[1]["expected_net_value"] == pytest.approx(30.0)
