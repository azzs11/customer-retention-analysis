"""Faithful rebuild of the original (leaky) churn pipeline. DO NOT FIX.

This module exists so the autopsy can reproduce the original "100% accuracy" claim and show why
it happened. ``tests/audit/test_legacy_fails.py`` asserts it fails the audit; a change that makes
it pass has erased the evidence the autopsy rests on.

Reproduced from ``legacy/notebooks/02_feature_engineering.ipynb`` (features and label) and
``legacy/app.py`` (feature order). The notebook contains no training code; the model settings come
from the saved pickle (scikit-learn ``RandomForestClassifier`` defaults, 100 trees) and the split
(80/20 stratified, seed 42) is an assumption recorded in the autopsy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from retention.ml import accuracy, fit_forest, roc_auc, split, standardise

LEGACY_FEATURES: tuple[str, ...] = (
    "Recency",
    "Frequency",
    "Monetary",
    "AvgOrderValue",
    "AvgDaysBetweenPurchases",
    "IsOneTimeBuyer",
)
CHURN_RECENCY_DAYS = 90  # the original definition, kept verbatim
SPLIT_SEED = 42


@dataclass(frozen=True, slots=True)
class LegacyRun:
    """Output of the original pipeline: its table, snapshot date and model scores."""

    rfm: pl.DataFrame
    snapshot: datetime
    accuracy: float
    roc_auc: float
    importances: dict[str, float]


def legacy_rfm(raw: pl.DataFrame) -> tuple[pl.DataFrame, datetime]:
    """Notebook cells 2-7: features *and* label from one snapshot at the last date in the data."""
    df = raw.drop_nulls("Customer ID").with_columns(TotalPrice=pl.col("Quantity") * pl.col("Price"))
    last = df["InvoiceDate"].max()
    if not isinstance(last, datetime):
        msg = "legacy pipeline needs at least one dated row with a customer ID"
        raise ValueError(msg)  # noqa: TRY004 - mirrors the notebook's implicit assumption
    snapshot = last + timedelta(days=1)
    sales = df.filter(pl.col("TotalPrice") > 0)  # cancellations dropped, not netted
    rfm = (
        sales.group_by("Customer ID")
        .agg(
            Recency=(pl.lit(snapshot) - pl.col("InvoiceDate").max()).dt.total_days(),
            Frequency=pl.col("Invoice").n_unique(),
            Monetary=pl.col("TotalPrice").sum(),
            Lifetime=(pl.lit(snapshot) - pl.col("InvoiceDate").min()).dt.total_days(),
        )
        .with_columns(
            Churned=(pl.col("Recency") > CHURN_RECENCY_DAYS).cast(pl.Int64),
            AvgOrderValue=pl.col("Monetary") / pl.col("Frequency"),
            AvgDaysBetweenPurchases=pl.col("Lifetime") / pl.col("Frequency"),
            IsOneTimeBuyer=(pl.col("Frequency") == 1).cast(pl.Int64),
        )
        .rename({"Customer ID": "customer_id"})
        .select("customer_id", *LEGACY_FEATURES, "Churned")
        .sort("customer_id")
    )
    return rfm, snapshot


def legacy_model(rfm: pl.DataFrame) -> tuple[float, float, dict[str, float]]:
    """Scaled Random Forest on the six app features, scored on a held-out 20%."""
    x = rfm.select(LEGACY_FEATURES).cast(pl.Float64).to_numpy().astype(np.float64)
    y = rfm["Churned"].to_numpy().astype(np.int64)
    x_tr, x_te, y_tr, y_te = split(x, y, SPLIT_SEED)
    x_tr, x_te = standardise(x_tr, x_te)
    forest = fit_forest(x_tr, y_tr, SPLIT_SEED)
    proba = forest.proba(x_te)
    importances = dict(
        zip(LEGACY_FEATURES, (round(float(v), 4) for v in forest.importances), strict=True)
    )
    return accuracy(y_te, (proba >= 0.5).astype(np.int64)), roc_auc(y_te, proba), importances


def run_legacy(raw: pl.DataFrame) -> LegacyRun:
    """Run the whole original pipeline."""
    rfm, snapshot = legacy_rfm(raw)
    accuracy, auc, importances = legacy_model(rfm)
    return LegacyRun(rfm, snapshot, accuracy, auc, importances)

