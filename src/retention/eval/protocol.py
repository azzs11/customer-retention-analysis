"""Expanding-window protocol: training snapshots strictly before each test cutoff.

For a test cutoff ``T`` every training snapshot ``t`` satisfies ``t + horizon <= T``, and all
training rows are built from transactions before ``T``. Nothing a model is fitted on can see
the test period.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import polars as pl

from retention.eval.labels import churn_labels
from retention.features.build import build


@dataclass(frozen=True, slots=True)
class Fold:
    """One test cutoff and the training snapshot cutoffs allowed for it."""

    test_cutoff: datetime
    train_cutoffs: tuple[datetime, ...]


def make_folds(
    test_cutoffs: list[date], train_start: date, step_days: int, horizon_days: int
) -> list[Fold]:
    """Build folds; every fold needs at least two training snapshots (fit + calibrate)."""
    folds: list[Fold] = []
    for test in sorted(test_cutoffs):
        t_test = datetime.combine(test, time())
        cutoffs: list[datetime] = []
        t = datetime.combine(train_start, time())
        while t + timedelta(days=horizon_days) <= t_test:
            cutoffs.append(t)
            t += timedelta(days=step_days)
        if len(cutoffs) < 2:
            msg = f"test cutoff {test} leaves fewer than two training snapshots"
            raise ValueError(msg)
        folds.append(Fold(t_test, tuple(cutoffs)))
    return folds


def snapshot(transactions: pl.DataFrame, cutoff: datetime, horizon_days: int) -> pl.DataFrame:
    """Features at ``cutoff`` plus the evaluation columns for the window after it.

    Columns added: ``value_at_risk`` (net spend in the ``horizon_days`` before the cutoff),
    ``churned`` (no purchase in the window), ``lost_value`` (value if churned) and, for the
    survival model, ``duration`` / ``observed`` (days to the next purchase, censored at the end
    of the data passed in).
    """
    features = build(transactions, cutoff)
    before = transactions.filter(
        (pl.col("invoice_ts") < cutoff)
        & (pl.col("invoice_ts") >= cutoff - timedelta(days=horizon_days))
    )
    value = before.group_by("customer_id").agg(
        value_at_risk=pl.col("amount").sum().clip(lower_bound=0.0)
    )
    labels = churn_labels(transactions, features["customer_id"], cutoff, horizon_days)
    after = transactions.filter(~pl.col("is_cancellation") & (pl.col("invoice_ts") >= cutoff))
    end = transactions["invoice_ts"].max()
    end_ts = end if isinstance(end, datetime) else cutoff
    next_buy = after.group_by("customer_id").agg(next_ts=pl.col("invoice_ts").min())
    censor_days = max((end_ts - cutoff).total_seconds() / 86400.0, 1e-3)
    return (
        features.join(value, on="customer_id", how="left")
        .with_columns(pl.col("value_at_risk").fill_null(0.0))
        .join(labels, on="customer_id", how="left")
        .join(next_buy, on="customer_id", how="left")
        .with_columns(
            lost_value=pl.col("value_at_risk") * pl.col("churned"),
            observed=pl.col("next_ts").is_not_null(),
            duration=pl.when(pl.col("next_ts").is_not_null())
            .then((pl.col("next_ts") - pl.lit(cutoff)).dt.total_seconds() / 86400.0 + 1e-3)
            .otherwise(pl.lit(censor_days)),
        )
        .drop("next_ts")
        .with_columns(snapshot=pl.lit(cutoff))
        .sort("customer_id")
    )


def training_set(transactions: pl.DataFrame, fold: Fold, horizon_days: int) -> pl.DataFrame:
    """Stack training snapshots built only from rows before the fold's test cutoff."""
    past = transactions.filter(pl.col("invoice_ts") < fold.test_cutoff)
    return pl.concat([snapshot(past, t, horizon_days) for t in fold.train_cutoffs])


NON_FEATURES: tuple[str, ...] = (
    "customer_id",
    "churned",
    "lost_value",
    "duration",
    "observed",
    "snapshot",
)
