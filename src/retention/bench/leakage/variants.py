"""Planted-leak variants of the real feature table, one seeded SQL transformation per leak type.

A variant is everything the Auditor would see from a pipeline with that leak: the feature table,
the label, the transactions the pipeline believes, the pipeline's own feature code (for the
point-in-time rebuild) and the label window it declares. Raw data is never modified; every
transformation runs in an in-memory DuckDB over copies of the clean tables.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib import resources
from typing import Any, Literal

import duckdb
import numpy as np
import polars as pl

from retention.audit.checks import FeatureBuilder
from retention.eval.protocol import NON_FEATURES
from retention.features.build import build

AGGREGATE_FEATURES: tuple[str, ...] = (
    "frequency",
    "gross_revenue",
    "net_revenue",
    "avg_order_value",
)
PROXY_COLUMN = "engagement_score"
ENCODED_COLUMN = "first_product_churn_rate"
EVAL_COLUMNS: tuple[str, ...] = ("churned", "value_at_risk")


@dataclass(frozen=True, slots=True)
class Base:
    """One clean replicate: a customer subsample, its transactions and its snapshot.

    ``snap`` holds ``customer_id``, the features, ``churned`` and ``value_at_risk``.
    """

    tx: pl.DataFrame
    snap: pl.DataFrame
    feature_cols: tuple[str, ...]
    cutoff: datetime
    horizon_days: int


@dataclass(frozen=True, slots=True)
class Variant:
    """What the Auditor sees from one pipeline."""

    leak: str
    strength: float | None
    table: pl.DataFrame
    feature_cols: tuple[str, ...]
    tx: pl.DataFrame
    builder: FeatureBuilder
    label_window: tuple[datetime, datetime]

    @property
    def features(self) -> pl.DataFrame:
        """``customer_id`` and the model inputs."""
        return self.table.select("customer_id", *self.feature_cols)

    @property
    def label(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        """The label as the pipeline defines it."""
        return self.table["churned"].to_numpy().astype(np.int64)


Generator = Callable[[Base, float, int], Variant]


def _sql(name: str) -> str:
    return resources.files("retention.bench.leakage").joinpath("sql", f"{name}.sql").read_text()


def _feature_sql(name: str) -> str:
    return resources.files("retention.features").joinpath("sql", f"{name}.sql").read_text()


def _duck(
    sql: str, params: dict[str, Any], tables: dict[str, pl.DataFrame], setup: str | None = None
) -> pl.DataFrame:
    con = duckdb.connect(":memory:", config={"threads": 1})
    try:
        for name, table in tables.items():
            con.register(name, table)
        if setup is not None:
            con.execute(setup, {k: v for k, v in params.items() if f"${k}" in setup})
        used = {k: v for k, v in params.items() if f"${k}" in sql}
        return con.sql(sql, params=used or None).pl()
    finally:
        con.close()


def make_base(
    tx: pl.DataFrame, snap: pl.DataFrame, customers: pl.Series, cutoff: datetime, horizon: int
) -> Base:
    """Restrict a full snapshot and its transactions to ``customers``."""
    keep = customers.implode()
    sub = snap.filter(pl.col("customer_id").is_in(keep)).sort("customer_id")
    skip = {*NON_FEATURES, *EVAL_COLUMNS}
    feature_cols = tuple(c for c in sub.columns if c not in skip)
    return Base(
        tx=tx.filter(pl.col("customer_id").is_in(keep)),
        snap=sub.select("customer_id", *feature_cols, *EVAL_COLUMNS),
        feature_cols=feature_cols,
        cutoff=cutoff,
        horizon_days=horizon,
    )


def noise(base: Base, seed: int) -> pl.DataFrame:
    """One standard-normal ``z`` and one uniform ``u`` per customer, from ``seed``."""
    rng = np.random.default_rng(seed)
    n = base.snap.height
    return pl.DataFrame(
        {
            "customer_id": base.snap["customer_id"],
            "z": rng.standard_normal(n),
            "u": rng.random(n),
        }
    )


def _honest_window(base: Base) -> tuple[datetime, datetime]:
    return base.cutoff, base.cutoff + timedelta(days=base.horizon_days)


def clean(base: Base) -> Variant:
    """Return the honest pipeline itself."""
    return Variant(
        "clean", None, base.snap, base.feature_cols, base.tx, build, _honest_window(base)
    )


def _join_lookup(lookup: pl.DataFrame, how: Literal["left", "inner"]) -> FeatureBuilder:
    """Feature code that builds honest features, then joins a static lookup table."""

    def builder(tx: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
        out = build(tx, cutoff).join(lookup, on="customer_id", how=how)
        return out.sort("customer_id", maintain_order=True)

    return builder


def _with_lookup(base: Base, leak: str, strength: float, lookup: pl.DataFrame) -> Variant:
    extra = tuple(c for c in lookup.columns if c != "customer_id")
    table = (
        base.snap.join(lookup, on="customer_id", how="left")
        .select("customer_id", *base.feature_cols, *extra, *EVAL_COLUMNS)
        .sort("customer_id")
    )
    return Variant(
        leak,
        strength,
        table,
        (*base.feature_cols, *extra),
        base.tx,
        _join_lookup(lookup, "left"),
        _honest_window(base),
    )


def label_proxy(base: Base, rho: float, seed: int) -> Variant:
    """Add a column correlated ``rho`` with the label, from a lookup without a time axis."""
    lookup = _duck(
        _sql("label_proxy"), {"rho": rho}, {"snap": base.snap, "noise": noise(base, seed)}
    )
    return _with_lookup(base, "label_proxy", rho, lookup)


def _lifetime_builder(lag_days: int) -> FeatureBuilder:
    def builder(tx: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
        honest = build(tx, cutoff)
        scope = _sql("lifetime_scope")
        params = {"cutoff": cutoff, "lag_days": lag_days}
        leaky = _duck(_feature_sql("frequency"), params, {"tx": tx}, scope).join(
            _duck(_feature_sql("monetary"), params, {"tx": tx}, scope), on="customer_id"
        )
        return (
            honest.drop(AGGREGATE_FEATURES)
            .join(leaky, on="customer_id", how="left")
            .select(honest.columns)
        )

    return builder


def lifetime_aggregates(base: Base, lag_days: float, seed: int) -> Variant:
    """Let order-count and spend features read ``lag_days`` past the cutoff."""
    del seed  # deterministic
    builder = _lifetime_builder(round(lag_days))
    features = builder(base.tx, base.cutoff)
    table = features.join(base.snap.select("customer_id", *EVAL_COLUMNS), on="customer_id")
    return Variant(
        "lifetime_aggregates",
        lag_days,
        table.sort("customer_id"),
        base.feature_cols,
        base.tx,
        builder,
        _honest_window(base),
    )


def window_overlap(base: Base, days: float, seed: int) -> Variant:
    """Start the label window ``days`` before the feature window ends."""
    del seed  # deterministic
    start = base.cutoff - timedelta(days=days)
    end = start + timedelta(days=base.horizon_days)
    label = _duck(
        _sql("overlap_label"),
        {"label_start": start, "label_end": end},
        {"tx": base.tx, "snap": base.snap},
    )
    table = base.snap.drop("churned").join(label, on="customer_id").select(base.snap.columns)
    return Variant(
        "window_overlap",
        days,
        table.with_columns(pl.col("churned").cast(base.snap["churned"].dtype)).sort("customer_id"),
        base.feature_cols,
        base.tx,
        build,
        (start, end),
    )


def duplicate_join(base: Base, share: float, seed: int) -> Variant:
    """Join to a lookup table that repeats the key of ``share`` of customers."""
    lookup = _duck(_sql("duplicate_join"), {"share": share}, {"noise": noise(base, seed)})
    table = base.snap.join(lookup, on="customer_id", how="inner").sort(
        "customer_id", maintain_order=True
    )
    return Variant(
        "duplicate_join",
        share,
        table,
        base.feature_cols,
        base.tx,
        _join_lookup(lookup, "inner"),
        _honest_window(base),
    )


def target_encoding(base: Base, smoothing: float, seed: int) -> Variant:
    """Target-encode each customer's first product with every label, smoothing ``m``."""
    del seed  # deterministic
    lookup = _duck(
        _sql("target_encoding"),
        {"cutoff": base.cutoff, "smoothing": smoothing},
        {"tx": base.tx, "snap": base.snap},
    )
    return _with_lookup(base, "target_encoding", smoothing, lookup)


def backdate_refunds(tx: pl.DataFrame, share: float, seed: int) -> pl.DataFrame:
    """Return ``tx`` with ``share`` of cancellation lines re-dated to their original order."""
    rng = np.random.default_rng(seed)
    txr = tx.with_row_index("row_id")
    rownoise = pl.DataFrame({"row_id": txr["row_id"], "u": rng.random(tx.height)})
    out = _duck(_sql("backdated_refunds"), {"share": share}, {"txr": txr, "rownoise": rownoise})
    return out.drop("row_id").cast(tx.schema)


def backdated_refunds(base: Base, share: float, seed: int) -> Variant:
    """Build features from transactions whose refunds carry the original order's date."""
    tx = backdate_refunds(base.tx, share, seed)
    features = build(tx, base.cutoff)
    table = features.join(base.snap.select("customer_id", *EVAL_COLUMNS), on="customer_id")
    return Variant(
        "backdated_refunds",
        share,
        table.sort("customer_id"),
        base.feature_cols,
        tx,
        build,
        _honest_window(base),
    )


GENERATORS: dict[str, Generator] = {
    "label_proxy": label_proxy,
    "lifetime_aggregates": lifetime_aggregates,
    "window_overlap": window_overlap,
    "duplicate_join": duplicate_join,
    "target_encoding": target_encoding,
    "backdated_refunds": backdated_refunds,
}
