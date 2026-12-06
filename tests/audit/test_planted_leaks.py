"""Every check must fail on a dataset with a known leak, and pass on a clean one.

A check that cannot catch its planted leak is a broken check.
"""

from datetime import datetime

import numpy as np
import polars as pl
import pytest

from retention.audit.checks import (
    Status,
    duplicate_keys,
    feature_provenance,
    label_derivation,
    point_in_time,
    refund_dating,
    shuffle_test,
    single_feature_oracle,
    stump_balanced_accuracy,
    too_good,
    window_overlap,
)
from retention.config import AuditConfig
from retention.features.build import build
from tests.audit.conftest import CUTOFF, future_window

XY = tuple[pl.DataFrame, pl.Series]


# ---------------------------------------------------------------- clean data passes everything
def test_clean_pipeline_passes_every_check(
    clean_xy: XY, shop: pl.DataFrame, cfg: AuditConfig
) -> None:
    x, y = clean_xy
    assert 0.2 < float(y.mean()) < 0.8  # type: ignore[arg-type]
    results = [
        label_derivation(x, y, cfg),
        single_feature_oracle(x, y, cfg),
        point_in_time(x, shop, CUTOFF, build),
        window_overlap(CUTOFF, *future_window()),
        shuffle_test(x, y, cfg, seed=1),
        too_good("roc_auc", 0.78, cfg),
    ]
    assert all(r.status is not Status.FAIL for r in results), [r.summary for r in results]
    # Recency is legitimately strong in this synthetic shop, so the oracle may WARN; the rest pass.
    assert [r.status for r in results if r.check != "single_feature_oracle"] == [Status.PASS] * 5


# ---------------------------------------------------------------- planted leaks
def test_label_derived_feature_fails_derivation(clean_xy: XY, cfg: AuditConfig) -> None:
    x, y = clean_xy
    rng = np.random.default_rng(0)
    # An innocently named feature that is a noisy-free transform of the label.
    leaky = x.with_columns(
        days_to_next_order=pl.Series(y.to_numpy() * 100 + rng.uniform(0, 50, x.height))
    )
    result = label_derivation(leaky, y, cfg)
    assert result.status is Status.FAIL
    assert result.evidence["culprits"] == ["days_to_next_order"]


def test_label_copy_fails_oracle_and_near_copy_warns(clean_xy: XY, cfg: AuditConfig) -> None:
    x, y = clean_xy
    rng = np.random.default_rng(1)
    arr = y.to_numpy().astype(float)
    exact = single_feature_oracle(x.with_columns(flag=pl.Series(arr)), y, cfg)
    assert exact.status is Status.FAIL
    # Flip ~6% of the copy: AUC ~0.94, between warn and fail.
    noisy = np.where(rng.random(arr.size) < 0.06, 1 - arr, arr)
    assert (
        single_feature_oracle(x.with_columns(flag=pl.Series(noisy)), y, cfg).status is Status.WARN
    )


def test_future_total_fails_point_in_time(shop: pl.DataFrame) -> None:
    def leaky_builder(tx: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
        base = build(tx, cutoff)
        lifetime = tx.group_by("customer_id").agg(
            lifetime_spend=pl.col("amount").sum()
        )  # ignores cutoff
        return base.join(lifetime, on="customer_id", how="left")

    result = point_in_time(leaky_builder(shop, CUTOFF), shop, CUTOFF, leaky_builder)
    assert result.status is Status.FAIL
    assert "lifetime_spend" in result.evidence["rows_changed"]
    assert "recency_days" not in result.evidence["rows_changed"]


def test_customers_only_seen_after_cutoff_fail_point_in_time(shop: pl.DataFrame) -> None:
    def leaky_builder(tx: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
        sees_future = tx.filter(pl.col("invoice_ts") >= cutoff).height > 0
        return build(tx, datetime(2099, 1, 1)) if sees_future else build(tx, cutoff)

    result = point_in_time(leaky_builder(shop, CUTOFF), shop, CUTOFF, leaky_builder)
    assert result.status is Status.FAIL
    assert result.evidence["customers_from_future"] > 0


@pytest.mark.parametrize(
    ("label_start", "label_end"),
    [
        (None, None),  # label from the same window (the original pipeline)
        (datetime(2010, 12, 1), datetime(2011, 3, 1)),  # starts before the features stop
        (datetime(2011, 1, 1), datetime(2011, 1, 1)),  # empty window
    ],
)
def test_overlapping_windows_fail(label_start: datetime | None, label_end: datetime | None) -> None:
    assert window_overlap(CUTOFF, label_start, label_end).status is Status.FAIL


def test_duplicated_rows_fail_shuffle_test(clean_xy: XY, cfg: AuditConfig) -> None:
    x, y = clean_xy
    # Each customer appears three times (e.g. a bad join), so copies straddle the folds.
    dup_x = pl.concat([x, x, x])
    dup_y = pl.concat([y, y, y])
    perm = np.random.default_rng(0).permutation(dup_x.height)
    result = shuffle_test(dup_x[perm], dup_y[perm], cfg, seed=3)
    assert result.status is Status.FAIL, result.evidence


def test_too_good_gate(cfg: AuditConfig) -> None:
    assert too_good("accuracy", 1.0, cfg).status is Status.FAIL
    assert too_good("accuracy", 0.97, cfg).status is Status.PASS


# ---------------------------------------------------------------- unit details
def test_stump_finds_exact_threshold_in_either_direction() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    assert stump_balanced_accuracy(x, np.array([0, 0, 1, 1, 0])) == 1.0
    assert stump_balanced_accuracy(x, np.array([1, 1, 0, 0, 1])) == 1.0
    assert stump_balanced_accuracy(x, np.array([1, 1, 1, 1, 1])) == 0.5
    tied = np.array([1.0, 1.0, 1.0, 1.0])
    assert stump_balanced_accuracy(tied, np.array([0, 1, 0, 1])) == 0.5


def test_oracle_skips_single_class_label(clean_xy: XY, cfg: AuditConfig) -> None:
    x, _ = clean_xy
    assert single_feature_oracle(x, np.zeros(x.height), cfg).status is Status.SKIP


def test_mismatched_lengths_raise(clean_xy: XY, cfg: AuditConfig) -> None:
    x, y = clean_xy
    with pytest.raises(ValueError, match="rows but label has"):
        label_derivation(x, y[:-1], cfg)


def test_duplicate_keys_fails_on_any_repeated_customer(clean_xy: XY) -> None:
    x, _ = clean_xy
    assert duplicate_keys(x).status is Status.PASS
    once = pl.concat([x, x.head(1)])
    result = duplicate_keys(once)
    assert result.status is Status.FAIL
    assert result.evidence["customers_repeated"] == 1


def test_feature_provenance_fails_on_a_joined_column(clean_xy: XY) -> None:
    x, _ = clean_xy
    registered = [c for c in x.columns if c != "customer_id"]
    assert feature_provenance(x, registered).status is Status.PASS
    joined = x.with_columns(engagement_score=pl.lit(0.5))
    result = feature_provenance(joined, registered)
    assert result.status is Status.FAIL
    assert result.evidence["unregistered"] == ["engagement_score"]


def test_refund_dating_fails_on_backdated_refunds(shop: pl.DataFrame, cfg: AuditConfig) -> None:
    from retention.bench.leakage.variants import backdate_refunds

    assert refund_dating(shop, cfg).status is Status.PASS
    assert refund_dating(backdate_refunds(shop, 1.0, seed=0), cfg).status is Status.FAIL
    assert refund_dating(shop.filter(~pl.col("is_cancellation")), cfg).status is Status.PASS
