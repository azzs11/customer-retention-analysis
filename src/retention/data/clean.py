"""Turn raw Online Retail II rows into a clean, point-in-time-safe transaction table.

Cancellations are kept as their own dated, negative lines (see ADR 0003) rather than being
subtracted from the original order: subtracting would move a future event into the past.
Each cancellation is matched only against *earlier* purchases of the same customer and
product, and clipped to what was actually bought, so features at any cutoff see exactly the
net spend that was knowable then.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import polars as pl

from retention.config import DataConfig
from retention.data.schema import CLEAN_SCHEMA

_RENAME = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_ts",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


@dataclass(slots=True)
class CleaningReport:
    """Row counts removed by each step, in order, so every drop is accounted for."""

    rows_in: int
    steps: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    cancellations: dict[str, int] = field(default_factory=dict[str, int])
    rows_out: int = 0

    def record(self, name: str, before: pl.DataFrame, after: pl.DataFrame) -> None:
        """Append one step's effect."""
        self.steps.append(
            {"step": name, "removed": before.height - after.height, "rows_after": after.height}
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view."""
        return asdict(self)


def _allocate_cancellations(purchases: pl.DataFrame, cancels: pl.DataFrame) -> pl.DataFrame:
    """Return, per cancellation line, the quantity and value backed by earlier purchases.

    Purchases are consumed latest-first within (customer, product), never using a purchase
    dated after the cancellation. The refund is valued at the prices of the lots it reverses,
    so a cancellation can never remove more money than was paid.
    """
    pools: dict[tuple[int, str], list[list[Any]]] = defaultdict(list)
    for cust, code, ts, qty, price in (
        purchases.sort("invoice_ts")
        .select("customer_id", "stock_code", "invoice_ts", "quantity", "price")
        .iter_rows()
    ):
        pools[(cust, code)].append([ts, qty, price])

    quantities: list[int] = []
    amounts: list[float] = []
    for cust, code, ts, qty in cancels.select(
        "customer_id", "stock_code", "invoice_ts", "quantity"
    ).iter_rows():
        need = -qty
        got = 0
        value = 0.0
        for lot in reversed(pools.get((cust, code), [])):
            if need == 0:
                break
            if lot[0] > ts:
                continue
            take = min(need, lot[1])
            lot[1] -= take
            need -= take
            got += take
            value += take * lot[2]
        quantities.append(-got)
        amounts.append(-value)
    return pl.DataFrame(
        {"quantity": quantities, "amount": amounts},
        schema={"quantity": pl.Int64, "amount": pl.Float64},
    )


def clean(raw: pl.DataFrame, cfg: DataConfig) -> tuple[pl.DataFrame, CleaningReport]:
    """Apply every cleaning rule and return the clean table with a report of what was removed."""
    report = CleaningReport(rows_in=raw.height)
    df = raw.drop("Description").rename(_RENAME)

    def step(name: str, new: pl.DataFrame) -> pl.DataFrame:
        report.record(name, df, new)
        return new

    df = step("missing_customer_id", df.drop_nulls("customer_id"))
    df = step("non_sale_invoice", df.filter(pl.col("invoice").str.contains(r"^C?\d{6}$")))
    code = pl.col("stock_code")
    is_non_product = code.is_in(list(cfg.non_product_codes))
    for prefix in cfg.non_product_prefixes:
        is_non_product = is_non_product | code.str.starts_with(prefix)
    df = step("non_product_code", df.filter(~is_non_product))
    df = step("exact_duplicate", df.unique(maintain_order=True))
    df = step("non_positive_price", df.filter(pl.col("price") > 0))
    is_cancel = pl.col("invoice").str.starts_with("C")
    consistent = (is_cancel & (pl.col("quantity") < 0)) | (~is_cancel & (pl.col("quantity") > 0))
    df = step("inconsistent_sign", df.filter(consistent))

    df = df.with_columns(is_cancellation=is_cancel)
    purchases = df.filter(~pl.col("is_cancellation"))
    cancels = df.filter(pl.col("is_cancellation")).sort("invoice_ts", maintain_order=True)
    allocation = _allocate_cancellations(purchases, cancels)
    backed = allocation["quantity"]
    report.cancellations = {
        "lines": cancels.height,
        "fully_matched": int((backed == cancels["quantity"]).sum()),
        "partially_matched": int(((backed != 0) & (backed != cancels["quantity"])).sum()),
        "unmatched": int((backed == 0).sum()),
    }
    cancels = (
        cancels.with_columns(allocation)
        .filter(pl.col("quantity") != 0)
        # Effective refund price per unit, consistent with the reversed lots.
        .with_columns(price=pl.col("amount") / pl.col("quantity"))
    )
    purchases = purchases.with_columns(amount=pl.col("quantity") * pl.col("price"))
    before = df
    df = pl.concat([purchases, cancels], how="diagonal")
    report.record("unbacked_cancellation", before, df)

    df = (
        df.select(list(CLEAN_SCHEMA.columns))
        .sort(["invoice_ts", "invoice", "stock_code", "quantity"])
    )
    report.rows_out = df.height
    return CLEAN_SCHEMA.validate(df), report
