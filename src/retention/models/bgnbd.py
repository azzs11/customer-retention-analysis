"""BG/NBD as a RetentionBench model: unsupervised, fitted on pre-cutoff purchase histories."""

from __future__ import annotations

import polars as pl

from retention.ml import FloatArray
from retention.models.btyd import BGNBDParams, fit_bgnbd, p_no_purchase


def _btyd_inputs(frame: pl.DataFrame) -> tuple[FloatArray, FloatArray, FloatArray]:
    cols = frame.select("btyd_x", "btyd_tx", "btyd_T").cast(pl.Float64)
    return cols["btyd_x"].to_numpy(), cols["btyd_tx"].to_numpy(), cols["btyd_T"].to_numpy()


class BGNBD:
    """P(no purchase in horizon) from the BG/NBD posterior at the test cutoff."""

    name = "bg_nbd"

    def __init__(self, horizon_days: int) -> None:
        """Create an unfitted model for the given horizon."""
        self.horizon_days = horizon_days
        self.params: BGNBDParams | None = None

    def fit(self, train: pl.DataFrame) -> None:
        """Fit population parameters on the most recent training snapshot's histories.

        BG/NBD needs no labels; the latest snapshot holds the longest pre-cutoff histories.
        """
        latest = train.filter(pl.col("snapshot") == train["snapshot"].max())
        self.params = fit_bgnbd(*_btyd_inputs(latest))

    def predict(self, test: pl.DataFrame) -> FloatArray:
        """Probability of no purchase in the horizon after the test cutoff."""
        if self.params is None:
            msg = "fit() must be called before predict()"
            raise RuntimeError(msg)
        return p_no_purchase(self.params, *_btyd_inputs(test), horizon=float(self.horizon_days))
