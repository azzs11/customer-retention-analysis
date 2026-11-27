"""Plain-language reasons for a customer's risk, from exact TreeSHAP contributions."""

from __future__ import annotations

import math

import numpy as np

from retention.ml import FloatArray

_PHRASES: dict[str, str] = {
    "recency_days": "last purchase {v:.0f} days ago",
    "frequency": "{v:.0f} orders so far",
    "gross_revenue": "£{v:,.0f} spent in total",
    "net_revenue": "£{v:,.0f} spent after returns",
    "avg_order_value": "£{v:,.0f} average order",
    "tenure_days": "customer for {v:.0f} days",
    "mean_gap_days": "usually {v:.0f} days between orders",
    "std_gap_days": "order gaps vary by {v:.0f} days",
    "last_gap_days": "previous gap was {v:.0f} days",
    "gap_trend": "latest gap is {v:.2f}x their usual",
    "return_rate": "{v:.0%} of spend returned",
    "btyd_x": "repeat purchases on {v:.0f} days",
    "btyd_tx": "{v:.0f} days between first and last order",
    "btyd_T": "first order {v:.0f} days ago",
    "value_at_risk": "£{v:,.0f} spent in the last 90 days",
}


_GAP_FEATURES = {"mean_gap_days", "std_gap_days", "last_gap_days", "gap_trend"}


def phrase(feature: str, value: float) -> str:
    """Describe one feature value in words; missing values are named as such."""
    if math.isnan(value):
        if feature in _GAP_FEATURES:
            return "too few orders to know their usual rhythm"
        return f"no {feature.replace('_', ' ')} yet"
    template = _PHRASES.get(feature)
    return template.format(v=value) if template else f"{feature.replace('_', ' ')} = {value:g}"


def top_reasons(
    contributions: FloatArray,
    values: FloatArray,
    features: list[str],
    n: int,
    value_at_risk: FloatArray | None = None,
) -> list[list[str]]:
    """For each customer, up to ``n`` features that *raise* their risk, strongest first.

    A list ranked by expected lost revenue also contains low-risk, high-value customers; for
    them the honest reason is the money at stake, so that is said instead of inventing a risk.
    ``contributions`` has one column per feature plus a trailing base-value column.
    """
    out: list[list[str]] = []
    for i, (row_c, row_v) in enumerate(zip(contributions[:, :-1], values, strict=True)):
        order = [int(j) for j in np.argsort(-row_c, kind="stable")[:n] if row_c[j] > 0]
        reasons = [phrase(features[j], float(row_v[j])) for j in order]
        # Collapse duplicate phrasings (several gap features can all be missing).
        reasons = list(dict.fromkeys(reasons))
        if not reasons:
            reasons = ["nothing in their behaviour raises risk"]
        if value_at_risk is not None and value_at_risk[i] > 0:
            reasons.append(f"£{value_at_risk[i]:,.0f} at stake")
        out.append(reasons)
    return out
