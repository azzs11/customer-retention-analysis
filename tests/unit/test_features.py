from datetime import datetime

import polars as pl
import pytest

from retention.config import load_data_config
from retention.data.clean import clean
from retention.features.build import FEATURE_GROUPS, build
from tests.factories import raw

CUTOFF = datetime(2010, 3, 1)


@pytest.fixture(scope="module")
def tx() -> pl.DataFrame:
    df, _ = clean(
        raw(
            [
                # customer 1: three purchase days (Jan 1, Jan 11 x2 invoices, Jan 31), one return
                ("100001", "22423", 10, "2010-01-01 09:00", 2.0, 1),  # 20
                ("100002", "22423", 5, "2010-01-11 09:00", 2.0, 1),  # 10
                ("100003", "85123A", 1, "2010-01-11 15:00", 10.0, 1),  # 10
                ("100004", "22423", 5, "2010-01-31 09:00", 2.0, 1),  # 10
                ("C100005", "22423", -5, "2010-02-10 09:00", 2.0, 1),  # -10
                # customer 2: one purchase
                ("100006", "22423", 1, "2010-02-20 12:00", 4.0, 2),
                # customer 3: only buys after the cutoff -> absent
                ("100007", "22423", 1, "2010-03-01 00:00", 4.0, 3),
                # customer 1 cancels after the cutoff -> must not count
                ("C100008", "22423", -10, "2010-03-05 09:00", 2.0, 1),
            ]
        ),
        load_data_config(),
    )
    return df


def test_one_row_per_customer_seen_before_cutoff(tx: pl.DataFrame) -> None:
    f = build(tx, CUTOFF)
    assert f["customer_id"].to_list() == [1, 2]


def test_hand_computed_values(tx: pl.DataFrame) -> None:
    row = build(tx, CUTOFF).filter(pl.col("customer_id") == 1).row(0, named=True)
    assert row["recency_days"] == 29  # Jan 31 -> Mar 1
    assert row["tenure_days"] == 59  # Jan 1 -> Mar 1
    assert row["frequency"] == 4
    assert row["gross_revenue"] == pytest.approx(50.0)
    assert row["net_revenue"] == pytest.approx(40.0)
    assert row["avg_order_value"] == pytest.approx(12.5)
    assert row["mean_gap_days"] == pytest.approx(15.0)  # gaps 10, 20
    assert row["std_gap_days"] == pytest.approx(7.0710678)
    assert row["last_gap_days"] == 20
    assert row["gap_trend"] == pytest.approx(20 / 15)
    assert row["return_rate"] == pytest.approx(0.2)
    # purchase days Jan 1, Jan 11, Jan 31 -> 2 repeat days, t_x = 30, T = 59
    assert (row["btyd_x"], row["btyd_tx"], row["btyd_T"]) == (2, 30, 59)


def test_single_purchase_customer_has_null_gaps_and_zero_returns(tx: pl.DataFrame) -> None:
    row = build(tx, CUTOFF).filter(pl.col("customer_id") == 2).row(0, named=True)
    assert row["mean_gap_days"] is None
    assert row["gap_trend"] is None
    assert row["return_rate"] == 0.0
    assert row["recency_days"] == 9


def test_cutoff_is_exclusive(tx: pl.DataFrame) -> None:
    later = build(tx, datetime(2010, 3, 1, 0, 0, 1))
    assert 3 in later["customer_id"].to_list()


def test_every_group_contributes_columns(tx: pl.DataFrame) -> None:
    f = build(tx, CUTOFF)
    assert len(FEATURE_GROUPS) == 7
    assert f.width == 15


def test_empty_history_gives_empty_frame(tx: pl.DataFrame) -> None:
    assert build(tx, datetime(2009, 1, 1)).height == 0
