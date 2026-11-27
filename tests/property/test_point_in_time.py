"""Rows dated at or after the cutoff must never change anything computed before it."""

from datetime import datetime, timedelta

import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from retention.config import load_data_config
from retention.data.clean import clean
from retention.features.build import build
from tests.factories import raw

CFG = load_data_config()
START = datetime(2010, 1, 1)
CUTOFF = datetime(2010, 4, 1)
SPAN_BEFORE = (CUTOFF - START).days * 24 - 1

Row = tuple[str, str, int, str, float, int]


@st.composite
def line(draw: st.DrawFn, before: bool) -> Row:
    hours = (
        draw(st.integers(0, SPAN_BEFORE))
        if before
        else draw(st.integers(SPAN_BEFORE + 1, SPAN_BEFORE + 2000))
    )
    ts = START + timedelta(hours=hours)
    cancel = draw(st.booleans()) and draw(st.booleans())
    qty = draw(st.integers(1, 20))
    inv = f"{'C' if cancel else ''}{draw(st.integers(100000, 999999))}"
    return (
        inv,
        draw(st.sampled_from(["22423", "85123A", "21232"])),
        -qty if cancel else qty,
        ts.strftime("%Y-%m-%d %H:%M"),
        draw(st.sampled_from([0.85, 2.1, 12.75])),
        draw(st.integers(1, 6)),
    )


def features(rows: list[Row]) -> pl.DataFrame:
    df, _ = clean(raw(rows), CFG)
    return build(df, CUTOFF)


@settings(max_examples=60, deadline=None)
@given(
    past=st.lists(line(before=True), min_size=1, max_size=40),
    future=st.lists(line(before=False), max_size=40),
)
def test_future_rows_never_change_features(past: list[Row], future: list[Row]) -> None:
    assert_frame_equal(features(past), features(past + future))


@settings(max_examples=40, deadline=None)
@given(rows=st.lists(line(before=True), min_size=1, max_size=40), seed=st.integers(0, 2**32 - 1))
def test_row_order_never_changes_features(rows: list[Row], seed: int) -> None:
    shuffled = pl.DataFrame({"i": range(len(rows))}).sample(fraction=1.0, shuffle=True, seed=seed)[
        "i"
    ]
    assert_frame_equal(features(rows), features([rows[i] for i in shuffled]))


@settings(max_examples=40, deadline=None)
@given(rows=st.lists(line(before=True), min_size=1, max_size=40))
def test_net_revenue_never_negative_and_returns_bounded(rows: list[Row]) -> None:
    f = features(rows)
    if f.height:
        assert (f["net_revenue"] >= -1e-9).all()
        assert f["return_rate"].is_between(0, 1 + 1e-9).all()
