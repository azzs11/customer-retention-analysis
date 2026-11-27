# pyright: basic, reportMissingTypeStubs=false
"""Weibull accelerated-failure-time model of days until the next purchase (lifelines).

Each training row is a customer at a snapshot; the event is their next purchase, censored at
the end of the pre-test data. P(no purchase within the horizon) = S(horizon | features).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from retention.ml import FloatArray

COVARIATES: tuple[str, ...] = (
    "recency_days",
    "frequency",
    "net_revenue",
    "tenure_days",
    "mean_gap_days",
    "return_rate",
)
_GAP_DEFAULT = "tenure_days"  # a single-purchase customer's "gap" so far is their tenure


class Survival:
    """Weibull AFT with log-scaled, standardised covariates."""

    name = "weibull_aft"

    def __init__(self, horizon_days: int, penalizer: float = 0.01) -> None:
        """Create an unfitted model."""
        self.horizon_days = horizon_days
        self.penalizer = penalizer
        self._mean: FloatArray | None = None
        self._std: FloatArray | None = None
        self._model: object | None = None

    def _design(self, frame: pl.DataFrame) -> FloatArray:
        x = frame.select(
            [
                pl.col(c).fill_null(pl.col(_GAP_DEFAULT)) if c == "mean_gap_days" else pl.col(c)
                for c in COVARIATES
            ]
        ).cast(pl.Float64)
        arr = np.log1p(np.clip(x.to_numpy(), 0.0, None))
        return np.nan_to_num(arr, nan=0.0)

    def fit(self, train: pl.DataFrame) -> None:
        """Fit the AFT model on stacked training snapshots."""
        import pandas as pd
        from lifelines import WeibullAFTFitter

        x = self._design(train)
        self._mean, self._std = x.mean(axis=0), x.std(axis=0) + 1e-9
        df = pd.DataFrame((x - self._mean) / self._std, columns=pd.Index(list(COVARIATES)))
        df["duration"] = train["duration"].to_numpy()
        df["observed"] = train["observed"].to_numpy().astype(int)
        model = WeibullAFTFitter(penalizer=self.penalizer)
        model.fit(df, duration_col="duration", event_col="observed")
        self._model = model

    def predict(self, test: pl.DataFrame) -> FloatArray:
        """Survival probability at the horizon = probability of no purchase in it."""
        import pandas as pd

        if self._model is None or self._mean is None or self._std is None:
            msg = "fit() must be called before predict()"
            raise RuntimeError(msg)
        df = pd.DataFrame(
            (self._design(test) - self._mean) / self._std, columns=pd.Index(list(COVARIATES))
        )
        surv = self._model.predict_survival_function(df, times=[float(self.horizon_days)])  # type: ignore[attr-defined]
        return np.asarray(surv.to_numpy()[0], dtype=np.float64)
