"""LightGBM on behavioural features, calibrated on a later, held-out training snapshot."""

from __future__ import annotations

import numpy as np
import polars as pl

from retention.ml import (
    Booster,
    FloatArray,
    Isotonic,
    booster_contributions,
    booster_to_text,
    fit_isotonic,
    fit_lightgbm,
    isotonic_table,
)
from retention.models.base import feature_matrix


class GBM:
    """Fit on all but the latest training snapshot; calibrate (isotonic) on the latest."""

    name = "lightgbm"

    def __init__(self, seed: int) -> None:
        """Create an unfitted model."""
        self.seed = seed
        self._cols: list[str] = []
        self._booster: Booster | None = None
        self._calibrate: Isotonic | None = None

    def fit(self, train: pl.DataFrame) -> None:
        """Temporal fit/calibration split inside the training period."""
        latest = train["snapshot"].max()
        fit_part = train.filter(pl.col("snapshot") != latest)
        cal_part = train.filter(pl.col("snapshot") == latest)
        self._cols, x = feature_matrix(fit_part)
        self._booster = fit_lightgbm(x, fit_part["churned"].to_numpy().astype(np.int64), self.seed)
        _, x_cal = feature_matrix(cal_part, self._cols)
        self._calibrate = fit_isotonic(
            self._booster.proba(x_cal), cal_part["churned"].to_numpy().astype(np.int64)
        )

    def predict(self, test: pl.DataFrame) -> FloatArray:
        """Calibrated probability of churn."""
        if self._booster is None or self._calibrate is None:
            msg = "fit() must be called before predict()"
            raise RuntimeError(msg)
        _, x = feature_matrix(test, self._cols)
        return self._calibrate(self._booster.proba(x))

    @property
    def features(self) -> list[str]:
        """Feature columns, in model order."""
        return list(self._cols)

    def contributions(self, test: pl.DataFrame) -> FloatArray:
        """Exact TreeSHAP contributions (log-odds) per feature, plus a base-value column."""
        if self._booster is None:
            msg = "fit() must be called before contributions()"
            raise RuntimeError(msg)
        _, x = feature_matrix(test, self._cols)
        return booster_contributions(self._booster, x)

    def export(self) -> tuple[str, tuple[list[float], list[float]]]:
        """Model as LightGBM text plus calibration breakpoints: no pickles, nothing executable."""
        if self._booster is None or self._calibrate is None:
            msg = "fit() must be called before export()"
            raise RuntimeError(msg)
        return booster_to_text(self._booster), isotonic_table(self._calibrate)
