"""Each generator must plant exactly its leak: the intended change, and nothing else."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from retention.audit.checks import Status, point_in_time
from retention.bench.leakage.variants import (
    AGGREGATE_FEATURES,
    ENCODED_COLUMN,
    PROXY_COLUMN,
    Base,
    backdate_refunds,
    backdated_refunds,
    clean,
    duplicate_join,
    label_proxy,
    lifetime_aggregates,
    make_base,
    target_encoding,
    window_overlap,
)
from retention.eval.protocol import snapshot

CUTOFF = datetime(2011, 1, 1)
H = 90


@pytest.fixture(scope="module")
def base(tx: pl.DataFrame) -> Base:
    snap = snapshot(tx, CUTOFF, H)
    return make_base(tx, snap, snap["customer_id"], CUTOFF, H)


def _same(a: pl.DataFrame, b: pl.DataFrame, cols: list[str]) -> None:
    assert a.select(cols).equals(b.select(cols))


def test_clean_variant_is_the_snapshot(base: Base) -> None:
    v = clean(base)
    assert v.table.equals(base.snap)
    assert v.label_window == (CUTOFF, CUTOFF + timedelta(days=H))


@pytest.mark.parametrize("rho", [0.3, 0.6, 0.9])
def test_label_proxy_adds_one_column_with_target_correlation(base: Base, rho: float) -> None:
    v = label_proxy(base, rho, seed=1)
    assert v.feature_cols == (*base.feature_cols, PROXY_COLUMN)
    _same(v.table, base.snap, base.snap.columns)
    corr = float(np.corrcoef(v.table[PROXY_COLUMN].to_numpy(), v.label)[0, 1])
    assert corr == pytest.approx(rho, abs=0.1)
    # A static lookup: the pipeline's own rebuild reproduces it, so point-in-time cannot see it.
    assert point_in_time(v.features, v.tx, CUTOFF, v.builder).status is Status.PASS


@pytest.mark.parametrize("lag", [7.0, 30.0])
def test_lifetime_aggregates_change_only_aggregates_of_later_buyers(base: Base, lag: float) -> None:
    v = lifetime_aggregates(base, lag, seed=0)
    others = [c for c in base.snap.columns if c not in AGGREGATE_FEATURES]
    _same(v.table, base.snap, others)
    later = (
        base.tx.filter(
            ~pl.col("is_cancellation")
            & (pl.col("invoice_ts") >= CUTOFF)
            & (pl.col("invoice_ts") < CUTOFF + timedelta(days=lag))
        )["customer_id"]
        .unique()
        .to_list()
    )
    changed = v.table.filter(pl.col("frequency") != base.snap["frequency"])["customer_id"]
    assert changed.len() > 0
    assert set(changed.to_list()) <= set(later)
    assert point_in_time(v.features, v.tx, CUTOFF, v.builder).status is Status.FAIL


@pytest.mark.parametrize("days", [7.0, 30.0])
def test_window_overlap_changes_only_the_label_of_edge_buyers(base: Base, days: float) -> None:
    v = window_overlap(base, days, seed=0)
    start = CUTOFF - timedelta(days=days)
    assert v.label_window == (start, start + timedelta(days=H))
    _same(v.table, base.snap, [c for c in base.snap.columns if c != "churned"])
    buys = base.tx.filter(~pl.col("is_cancellation"))
    edge = buys.filter(
        ((pl.col("invoice_ts") >= start) & (pl.col("invoice_ts") < CUTOFF))
        | (
            (pl.col("invoice_ts") >= start + timedelta(days=H))
            & (pl.col("invoice_ts") < CUTOFF + timedelta(days=H))
        )
    )["customer_id"].to_list()
    changed = v.table.filter(pl.col("churned") != base.snap["churned"])["customer_id"].to_list()
    assert changed
    assert set(changed) <= set(edge)


@pytest.mark.parametrize("share", [0.05, 0.2])
def test_duplicate_join_repeats_whole_rows_only(base: Base, share: float) -> None:
    v = duplicate_join(base, share, seed=3)
    assert v.table.unique(maintain_order=True).equals(base.snap)
    extra = v.table.height - base.snap.height
    assert extra == v.table["customer_id"].is_duplicated().sum() // 2
    assert extra / base.snap.height == pytest.approx(share, abs=0.05)
    assert point_in_time(v.features, v.tx, CUTOFF, v.builder).status is Status.PASS


@pytest.mark.parametrize("m", [0.0, 10.0])
def test_target_encoding_is_the_smoothed_label_mean_of_the_first_product(
    base: Base, m: float
) -> None:
    v = target_encoding(base, m, seed=0)
    assert v.feature_cols == (*base.feature_cols, ENCODED_COLUMN)
    _same(v.table, base.snap, base.snap.columns)
    first = (
        base.tx.filter(~pl.col("is_cancellation") & (pl.col("invoice_ts") < CUTOFF))
        .sort("invoice_ts", "stock_code")
        .group_by("customer_id")
        .agg(product=pl.col("stock_code").first())
    )
    t = v.table.join(first, on="customer_id")
    prior = float(t["churned"].mean())  # type: ignore[arg-type]
    expect = t.group_by("product").agg(e=(pl.col("churned").sum() + m * prior) / (pl.len() + m))
    got = t.join(expect, on="product")
    assert np.allclose(got[ENCODED_COLUMN].to_numpy(), got["e"].to_numpy())


def test_backdating_moves_only_refund_dates_to_an_earlier_purchase(tx: pl.DataFrame) -> None:
    out = backdate_refunds(tx, 1.0, seed=0)
    assert out.schema == tx.schema
    assert out.drop("invoice_ts").equals(tx.drop("invoice_ts"))
    moved = (out["invoice_ts"] != tx["invoice_ts"]).to_numpy()
    assert moved.any()
    assert tx.filter(pl.Series(moved))["is_cancellation"].all()
    assert (out["invoice_ts"] <= tx["invoice_ts"]).all()
    buys = tx.filter(~pl.col("is_cancellation")).select("customer_id", "stock_code", "invoice_ts")
    hits = out.filter(pl.Series(moved)).join(
        buys, on=["customer_id", "stock_code", "invoice_ts"], how="semi"
    )
    assert hits.height == int(moved.sum())
    assert backdate_refunds(tx, 0.0, seed=0).equals(tx)


def test_backdated_refunds_change_only_refund_based_features(base: Base) -> None:
    v = backdated_refunds(base, 1.0, seed=0)
    keep = [c for c in base.snap.columns if c not in ("net_revenue", "return_rate")]
    _same(v.table, base.snap, keep)
    # The timestamps lie, so the pipeline's own rebuild agrees with itself.
    assert point_in_time(v.features, v.tx, CUTOFF, v.builder).status is Status.PASS
