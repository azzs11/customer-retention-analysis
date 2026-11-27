"""Pandera schemas for the raw and cleaned transaction tables."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "Invoice": pa.Column(pl.String, pa.Check.str_matches(r"^[CA]?\d{6}$")),
        "StockCode": pa.Column(pl.String),
        "Description": pa.Column(pl.String, nullable=True),
        "Quantity": pa.Column(pl.Int64),
        "InvoiceDate": pa.Column(pl.Datetime("ms")),
        "Price": pa.Column(pl.Float64),
        "Customer ID": pa.Column(pl.Int64, nullable=True),
        "Country": pa.Column(pl.String),
    },
    strict=True,
    name="raw_online_retail_ii",
)

CLEAN_SCHEMA = pa.DataFrameSchema(
    {
        "invoice": pa.Column(pl.String, pa.Check.str_matches(r"^C?\d{6}$")),
        "stock_code": pa.Column(pl.String),
        "customer_id": pa.Column(pl.Int64, pa.Check.gt(0)),
        "invoice_ts": pa.Column(pl.Datetime("ms")),
        "quantity": pa.Column(pl.Int64, pa.Check.ne(0)),
        "price": pa.Column(pl.Float64, pa.Check.gt(0)),
        "amount": pa.Column(pl.Float64),
        "is_cancellation": pa.Column(pl.Boolean),
        "country": pa.Column(pl.String),
    },
    checks=[
        # Purchases are positive, cancellations negative.
        pa.Check(
            lambda data: data.lazyframe.select(  # pyright: ignore[reportUnknownLambdaType, reportUnknownMemberType]
                (pl.col("quantity") < 0) == pl.col("is_cancellation")
            ),
            name="sign_matches_cancellation_flag",
        ),
    ],
    strict=True,
    name="clean_transactions",
)
