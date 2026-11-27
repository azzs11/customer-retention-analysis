"""Whom to contact: expected net value of a retention contact, and the policy that maximises it.

For customer i with churn probability p_i and value at risk V_i, a contact costing c that saves
a lost customer with probability s is worth  s * p_i * V_i - c  in expectation. The save rate s
is an assumption (the data has no campaign records), so every result is reported over a grid.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from retention.ml import FloatArray, IntArray


def expected_net_value(
    p: FloatArray, value: FloatArray, save_rate: float, cost: float
) -> FloatArray:
    """Return the expected gain of contacting each customer."""
    return save_rate * p * value - cost


def plan_contacts(
    p: FloatArray, value: FloatArray, save_rate: float, cost: float, max_contacts: int
) -> IntArray:
    """Choose whom to contact: highest expected net value first, only while it is positive.

    With one save rate and one cost for everyone this is exactly optimal for a contact cap:
    the objective is a sum of independent per-customer gains.
    """
    gain = expected_net_value(p, value, save_rate, cost)
    order = np.argsort(-gain, kind="stable")
    positive = int((gain > 0).sum())
    return np.asarray(order[: min(max_contacts, positive)], dtype=np.int64)


def top_k_by_probability(p: FloatArray, max_contacts: int) -> IntArray:
    """Pick the naive list: most likely to leave, whatever they are worth."""
    return np.asarray(np.argsort(-p, kind="stable")[:max_contacts], dtype=np.int64)


def top_k_active_by_probability(p: FloatArray, value: FloatArray, max_contacts: int) -> IntArray:
    """Pick a fairer naive list: most likely to leave among customers with value at risk."""
    active = np.flatnonzero(value > 0)
    order = active[np.argsort(-p[active], kind="stable")]
    return np.asarray(order[:max_contacts], dtype=np.int64)


def realised_net_value(
    lost_value: FloatArray, contacted: IntArray, save_rate: float, cost: float
) -> float:
    """Return what a list would have earned given who was lost: s * lost value - c * n."""
    return float(save_rate * lost_value[contacted].sum() - cost * contacted.size)


def evaluate_policies(
    p: FloatArray,
    value: FloatArray,
    lost_value: FloatArray,
    save_rates: list[float],
    budgets: list[float],
    cost: float,
) -> list[dict[str, Any]]:
    """Compare the value-aware plan with top-k-by-probability on realised outcomes."""
    rows: list[dict[str, Any]] = []
    n = p.size
    for budget in budgets:
        cap = math.ceil(budget * n)
        naive = top_k_by_probability(p, cap)
        active = top_k_active_by_probability(p, value, cap)
        for s in save_rates:
            plan = plan_contacts(p, value, s, cost, cap)
            rows.append(
                {
                    "budget": budget,
                    "max_contacts": cap,
                    "save_rate": s,
                    "plan_contacts": int(plan.size),
                    "plan_net_value": round(realised_net_value(lost_value, plan, s, cost), 2),
                    "top_k_contacts": int(naive.size),
                    "top_k_net_value": round(realised_net_value(lost_value, naive, s, cost), 2),
                    "top_k_active_net_value": round(
                        realised_net_value(lost_value, active, s, cost), 2
                    ),
                }
            )
    return rows


def net_value_curve(
    p: FloatArray, value: FloatArray, save_rate: float, cost: float, points: int = 50
) -> list[dict[str, float]]:
    """Return expected cumulative net value as the contact list grows."""
    gain = np.sort(expected_net_value(p, value, save_rate, cost))[::-1]
    cumulative = np.cumsum(gain)
    steps = np.unique(np.linspace(1, gain.size, min(points, gain.size)).astype(int))
    return [
        {"contacts": int(k), "expected_net_value": round(float(cumulative[k - 1]), 2)}
        for k in steps
    ]
