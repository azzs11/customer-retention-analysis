"""Common interface for RetentionBench models."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import polars as pl

from retention.eval.protocol import NON_FEATURES
from retention.ml import FloatArray


class ChurnModel(Protocol):
    """Fits on stacked training snapshots and returns P(no purchase in horizon) per customer."""

    name: str

    def fit(self, train: pl.DataFrame) -> None:
        """Fit on training snapshots (all built from data before the test cutoff)."""
        ...

    def predict(self, test: pl.DataFrame) -> FloatArray:
        """Probability each test customer makes no purchase in the horizon."""
        ...


def feature_matrix(
    frame: pl.DataFrame, columns: list[str] | None = None
) -> tuple[list[str], FloatArray]:
    """Numeric feature columns as a float matrix (NaN for missing)."""
    cols = columns or [c for c in frame.columns if c not in NON_FEATURES]
    return cols, frame.select(cols).cast(pl.Float64).fill_null(np.nan).to_numpy().astype(np.float64)
