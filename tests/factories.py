"""Tiny hand-built transaction tables for tests."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import polars as pl

RAW_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]


def raw(rows: Sequence[tuple[str, str, int, str, float, int | None]]) -> pl.DataFrame:
    """Rows are (invoice, stock_code, quantity, 'YYYY-MM-DD HH:MM', price, customer_id)."""
    return pl.DataFrame(
        {
            "Invoice": [r[0] for r in rows],
            "StockCode": [r[1] for r in rows],
            "Description": ["item"] * len(rows),
            "Quantity": [r[2] for r in rows],
            "InvoiceDate": [datetime.strptime(r[3], "%Y-%m-%d %H:%M") for r in rows],
            "Price": [r[4] for r in rows],
            "Customer ID": [r[5] for r in rows],
            "Country": ["United Kingdom"] * len(rows),
        },
        schema={
            "Invoice": pl.String,
            "StockCode": pl.String,
            "Description": pl.String,
            "Quantity": pl.Int64,
            "InvoiceDate": pl.Datetime("ms"),
            "Price": pl.Float64,
            "Customer ID": pl.Int64,
            "Country": pl.String,
        },
    )
