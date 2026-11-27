from datetime import date, datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from retention.eval.protocol import NON_FEATURES, make_folds, snapshot, training_set
from tests.bench.conftest import BENCH, STUDY


def test_every_training_label_window_ends_before_the_test_cutoff() -> None:
    folds = make_folds(list(BENCH.test_cutoffs), BENCH.train_start, BENCH.train_step_days, 90)
    for fold in folds:
        assert len(fold.train_cutoffs) >= 2
        assert all(t + timedelta(days=90) <= fold.test_cutoff for t in fold.train_cutoffs)


def test_too_few_snapshots_is_an_error() -> None:
    with pytest.raises(ValueError, match="fewer than two"):
        make_folds([date(2010, 8, 1)], date(2010, 5, 1), 30, 90)


def test_training_set_ignores_everything_from_the_test_period(tx: pl.DataFrame) -> None:
    fold = make_folds([date(2011, 1, 1)], BENCH.train_start, BENCH.train_step_days, 90)[0]
    past_only = tx.filter(pl.col("invoice_ts") < fold.test_cutoff)
    assert_frame_equal(training_set(tx, fold, 90), training_set(past_only, fold, 90))


def test_snapshot_columns_and_definitions(tx: pl.DataFrame) -> None:
    cutoff = datetime(2011, 1, 1)
    snap = snapshot(tx, cutoff, STUDY.horizon_days)
    assert set(NON_FEATURES) | {"value_at_risk"} <= set(snap.columns)
    assert (snap["value_at_risk"] >= 0).all()
    assert (snap["lost_value"] == snap["value_at_risk"] * snap["churned"]).all()
    assert (snap["duration"] > 0).all()
    # Anyone who bought inside the label window was observed to purchase again.
    assert snap.filter(pl.col("churned") == 0)["observed"].all()
