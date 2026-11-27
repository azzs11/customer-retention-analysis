"""Tiny hand-built transaction tables for tests."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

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


def synthetic_shop(
    n_customers: int = 300, start: str = "2010-01-01", days: int = 540, seed: int = 0
) -> pl.DataFrame:
    """Raw-schema transactions from customers with different buying rates and lifetimes.

    Some customers stop buying part-way through, so a forward label has real signal but is not
    a function of any one feature. Includes a few cancellations.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    t0 = datetime.strptime(start, "%Y-%m-%d")
    rows: list[tuple[str, str, int, str, float, int | None]] = []
    invoice = 500000
    codes = ["22423", "85123A", "21232", "47566"]
    for cust in range(1, n_customers + 1):
        rate = rng.gamma(2.0, 1 / 40)  # purchases per day
        first = rng.uniform(0, days * 0.9)
        death = first + rng.exponential(days * 0.7)
        day = first
        while day < min(death, days):
            invoice += 1
            ts = t0 + timedelta(days=float(day), hours=float(rng.uniform(8, 18)))
            for _ in range(int(rng.integers(1, 4))):
                code = codes[int(rng.integers(0, len(codes)))]
                qty = int(rng.integers(1, 12))
                price = float(rng.choice([0.85, 2.1, 4.95, 12.75]))
                rows.append((str(invoice), code, qty, ts.strftime("%Y-%m-%d %H:%M"), price, cust))
                if rng.random() < 0.03:
                    invoice += 1
                    later = ts + timedelta(days=float(rng.uniform(0, 20)))
                    rows.append(
                        (f"C{invoice}", code, -qty, later.strftime("%Y-%m-%d %H:%M"), price, cust)
                    )
            day += rng.exponential(1 / rate)
    return raw(rows)
