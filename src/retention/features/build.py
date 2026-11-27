"""Build one row of features per customer as of a cutoff, using only earlier transactions.

Each feature group is one SQL file in ``sql/``. All of them read the ``tx_before`` view, which
is the only place the cutoff filter is applied, so no group can see the future by accident.
"""

from __future__ import annotations

from datetime import datetime
from importlib import resources

import duckdb
import polars as pl

FEATURE_GROUPS: tuple[str, ...] = (
    "recency",
    "frequency",
    "monetary",
    "tenure",
    "gaps",
    "returns",
    "btyd",
)


def _sql(name: str) -> str:
    return resources.files("retention.features").joinpath("sql", f"{name}.sql").read_text("utf-8")


def _query(con: duckdb.DuckDBPyConnection, group: str, cutoff: datetime) -> pl.DataFrame:
    sql = _sql(group)
    params = {"cutoff": cutoff} if "$cutoff" in sql else None
    return con.sql(sql, params=params).pl()


def build(transactions: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
    """Return features for every customer with at least one purchase before ``cutoff``.

    ``cutoff`` is exclusive: a line timestamped exactly at the cutoff is not seen.
    """
    # One thread: parallel float aggregation sums in a varying order, which changes the last
    # bits between runs and can flip a downstream tree split. Reproducibility beats ~0.2 s.
    con = duckdb.connect(":memory:", config={"threads": 1})
    try:
        con.register("tx", transactions)
        con.execute(_sql("_scope"), {"cutoff": cutoff})
        out = _query(con, "recency", cutoff)
        for group in FEATURE_GROUPS[1:]:
            out = out.join(_query(con, group, cutoff), on="customer_id", how="left")
    finally:
        con.close()
    return out.sort("customer_id")
