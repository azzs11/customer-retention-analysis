from datetime import datetime

import polars as pl

from retention.config import load_data_config
from retention.data.clean import clean
from tests.factories import raw

CFG = load_data_config()


def lines(df: pl.DataFrame) -> list[tuple[str, str, int]]:
    return sorted(df.select("invoice", "stock_code", "quantity").iter_rows())


def test_drops_unattributable_fee_dup_and_free_rows() -> None:
    df, report = clean(
        raw(
            [
                ("100001", "85123A", 2, "2010-01-01 10:00", 2.5, 1),
                ("100001", "85123A", 2, "2010-01-01 10:00", 2.5, 1),  # exact duplicate
                ("100002", "85123A", 1, "2010-01-02 10:00", 2.5, None),  # no customer
                ("100003", "POST", 1, "2010-01-03 10:00", 18.0, 1),  # postage
                ("100004", "gift_0001_10", 1, "2010-01-03 10:00", 8.0, 1),  # gift voucher
                ("100005", "22423", 1, "2010-01-04 10:00", 0.0, 1),  # free
                ("A00006", "B", 1, "2010-01-05 10:00", -5.0, 1),  # bad-debt adjustment
            ]
        ),
        CFG,
    )
    assert lines(df) == [("100001", "85123A", 2)]
    removed = {s["step"]: s["removed"] for s in report.steps}
    assert removed == {
        "missing_customer_id": 1,
        "non_sale_invoice": 1,
        "non_product_code": 2,
        "exact_duplicate": 1,
        "non_positive_price": 1,
        "inconsistent_sign": 0,
        "unbacked_cancellation": 0,
    }
    assert report.rows_in == 7
    assert report.rows_out == 1


def test_cancellation_is_kept_as_its_own_dated_negative_line() -> None:
    df, report = clean(
        raw(
            [
                ("100001", "22423", 10, "2010-01-01 10:00", 3.0, 7),
                ("C100002", "22423", -4, "2010-02-01 10:00", 3.0, 7),
            ]
        ),
        CFG,
    )
    cancel = df.filter(pl.col("is_cancellation"))
    assert cancel["quantity"].to_list() == [-4]
    assert cancel["amount"].to_list() == [-12.0]
    assert cancel["invoice_ts"].to_list() == [datetime(2010, 2, 1, 10)]
    # The original purchase is untouched: netting happens by summing up to a cutoff.
    assert df.filter(~pl.col("is_cancellation"))["quantity"].to_list() == [10]
    assert report.cancellations == {
        "lines": 1,
        "fully_matched": 1,
        "partially_matched": 0,
        "unmatched": 0,
    }


def test_cancellation_never_matches_a_later_purchase() -> None:
    df, report = clean(
        raw(
            [
                ("C100001", "22423", -5, "2010-01-01 10:00", 3.0, 7),
                ("100002", "22423", 5, "2010-02-01 10:00", 3.0, 7),
            ]
        ),
        CFG,
    )
    assert lines(df) == [("100002", "22423", 5)]
    assert report.cancellations["unmatched"] == 1


def test_cancellation_is_clipped_to_what_was_bought() -> None:
    df, report = clean(
        raw(
            [
                ("100001", "22423", 3, "2010-01-01 10:00", 3.0, 7),
                ("C100002", "22423", -10, "2010-02-01 10:00", 3.0, 7),
            ]
        ),
        CFG,
    )
    assert df.filter(pl.col("is_cancellation"))["quantity"].to_list() == [-3]
    assert report.cancellations["partially_matched"] == 1


def test_cancellations_consume_latest_lots_and_do_not_double_count() -> None:
    df, _ = clean(
        raw(
            [
                ("100001", "22423", 2, "2010-01-01 10:00", 3.0, 7),
                ("100002", "22423", 2, "2010-01-10 10:00", 3.0, 7),
                ("C100003", "22423", -3, "2010-01-20 10:00", 3.0, 7),
                ("C100004", "22423", -3, "2010-01-21 10:00", 3.0, 7),
                ("C100005", "22423", -1, "2010-01-21 10:00", 3.0, 8),  # other customer
            ]
        ),
        CFG,
    )
    cancels = df.filter(pl.col("is_cancellation")).sort("invoice")
    # 4 bought in total, so only 4 can ever be cancelled; customer 8 bought nothing.
    assert cancels.select("invoice", "quantity").rows() == [("C100003", -3), ("C100004", -1)]


def test_inconsistent_signs_are_dropped() -> None:
    df, report = clean(
        raw(
            [
                ("100001", "22423", -2, "2010-01-01 10:00", 3.0, 7),
                ("C100002", "22423", 2, "2010-01-02 10:00", 3.0, 7),
            ]
        ),
        CFG,
    )
    assert df.height == 0
    assert {s["step"]: s["removed"] for s in report.steps}["inconsistent_sign"] == 2


def test_output_types_and_integer_ids() -> None:
    df, _ = clean(raw([("100001", "22423", 1, "2010-01-01 10:00", 3.0, 12346)]), CFG)
    assert df.schema["customer_id"] == pl.Int64
    assert df["customer_id"].to_list() == [12346]
    assert "Description" not in df.columns


def test_cancellation_is_valued_at_the_price_originally_paid() -> None:
    df, _ = clean(
        raw(
            [
                ("100001", "22423", 2, "2010-01-01 10:00", 1.0, 7),
                ("100002", "22423", 2, "2010-01-05 10:00", 3.0, 7),
                ("C100003", "22423", -3, "2010-01-09 10:00", 9.99, 7),
            ]
        ),
        CFG,
    )
    cancel = df.filter(pl.col("is_cancellation")).row(0, named=True)
    # latest lot first: 2 @ 3.0 + 1 @ 1.0
    assert cancel["amount"] == -7.0
    assert cancel["quantity"] == -3
