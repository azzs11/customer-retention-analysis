"""The honest version of the original idea: churn risk as a monotone function of recency.

The mapping from recency to probability is learned (isotonic regression) on training
snapshots only, so it is tuned without touching the test period.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from retention.ml import FloatArray, Isotonic, fit_isotonic


class RecencyRule:
    """P(churn) = isotonic(recency_days)."""

    name = "recency_rule"

    def __init__(self) -> None:
        """Create an unfitted rule."""
        self._map: Isotonic | None = None

    def fit(self, train: pl.DataFrame) -> None:
        """Learn the recency-to-risk curve."""
        self._map = fit_isotonic(
            train["recency_days"].cast(pl.Float64).to_numpy(),
            train["churned"].to_numpy().astype(np.int64),
        )

    def predict(self, test: pl.DataFrame) -> FloatArray:
        """Look up each customer's recency on the learned curve."""
        if self._map is None:
            msg = "fit() must be called before predict()"
            raise RuntimeError(msg)
        return self._map(test["recency_days"].cast(pl.Float64).to_numpy())


class ValueOnly:
    """Reference, not a model: one churn rate for everyone, so the ranking is by value alone.

    Shows how much of lost-revenue capture comes from knowing who spends, before any churn signal.
    """

    name = "value_only"

    def __init__(self) -> None:
        """Create an unfitted reference."""
        self._rate: float | None = None

    def fit(self, train: pl.DataFrame) -> None:
        """Remember the training churn rate."""
        self._rate = float(train["churned"].cast(pl.Float64).mean())  # type: ignore[arg-type]

    def predict(self, test: pl.DataFrame) -> FloatArray:
        """Return the same probability for every customer."""
        if self._rate is None:
            msg = "fit() must be called before predict()"
            raise RuntimeError(msg)
        return np.full(test.height, self._rate)
