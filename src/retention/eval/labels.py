"""Forward-looking churn labels: did the customer buy within the horizon after the cutoff."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl


def churn_labels(
    transactions: pl.DataFrame, customers: pl.Series, cutoff: datetime, horizon_days: int
) -> pl.DataFrame:
    """Return ``customer_id, churned`` for ``customers``.

    ``churned`` is 1 when the customer makes no purchase in ``[cutoff, cutoff + horizon)``.
    The label window starts exactly where the feature window ends, so the two never overlap.
    """
    end = cutoff + timedelta(days=horizon_days)
    buyers = (
        transactions.filter(
            ~pl.col("is_cancellation")
            & (pl.col("invoice_ts") >= cutoff)
            & (pl.col("invoice_ts") < end)
        )
        .select("customer_id")
        .unique()
    )
    return (
        pl.DataFrame({"customer_id": customers})
        .with_columns(
            churned=(~pl.col("customer_id").is_in(buyers["customer_id"].implode())).cast(pl.Int8)
        )
        .sort("customer_id")
    )
