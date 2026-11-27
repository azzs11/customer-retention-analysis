from datetime import datetime

import polars as pl

from retention.config import load_data_config
from retention.data.clean import clean
from retention.eval.labels import churn_labels
from tests.factories import raw


def test_label_uses_only_the_window_after_the_cutoff() -> None:
    tx, _ = clean(
        raw(
            [
                ("100001", "22423", 1, "2010-01-01 10:00", 1.0, 1),
                ("100002", "22423", 1, "2010-03-01 00:00", 1.0, 1),  # first instant of window
                ("100003", "22423", 1, "2010-01-01 10:00", 1.0, 2),
                ("100004", "22423", 1, "2010-05-30 00:00", 1.0, 2),  # exactly at window end
                ("100005", "22423", 1, "2010-01-01 10:00", 1.0, 3),
                ("C100006", "22423", -1, "2010-03-05 10:00", 1.0, 3),  # a return is not a purchase
            ]
        ),
        load_data_config(),
    )
    out = churn_labels(tx, pl.Series([3, 1, 2, 4]), datetime(2010, 3, 1), 90)
    assert out.rows() == [(1, 0), (2, 1), (3, 1), (4, 1)]
