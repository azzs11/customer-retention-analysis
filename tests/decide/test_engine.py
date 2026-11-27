from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from retention.config import load_data_config
from retention.data.clean import clean
from retention.decide.engine import DecisionConfig, run_decision
from retention.eval.protocol import make_folds, snapshot, training_set
from retention.models.gbm import GBM
from retention.models.persist import load_model, save_model
from tests.factories import synthetic_shop

CFG = DecisionConfig(
    eval_cutoff=date(2011, 1, 1),
    live_cutoff=date(2011, 6, 1),
    save_rates=(0.1, 0.3),
    cost_per_contact=5.0,
    budgets=(0.1, 0.2),
    reasons_per_customer=2,
)


@pytest.fixture(scope="module")
def tx() -> pl.DataFrame:
    return clean(synthetic_shop(n_customers=400, seed=5), load_data_config())[0]


def test_saved_model_predicts_exactly_like_the_fitted_one(tx: pl.DataFrame, tmp_path: Path) -> None:
    fold = make_folds([date(2011, 1, 1)], date(2010, 5, 1), 30, 90)[0]
    model = GBM(seed=3)
    model.fit(training_set(tx, fold, 90))
    test = snapshot(tx, datetime(2011, 1, 1), 90)
    text, calibration = model.export()
    save_model(tmp_path, text, calibration, model.features, {"note": "test"})
    loaded = load_model(tmp_path)
    np.testing.assert_allclose(loaded.predict(test), model.predict(test), atol=1e-12)
    np.testing.assert_allclose(loaded.contributions(test), model.contributions(test), atol=1e-9)
    assert not list(tmp_path.glob("*.pkl"))


def test_missing_model_files_are_named(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"lightgbm\.txt"):
        load_model(tmp_path)


def test_run_decision(tx: pl.DataFrame, tmp_path: Path) -> None:
    results, live = run_decision(tx, CFG, date(2010, 5, 1), 30, 90, 3, "a" * 64, tmp_path)
    assert len(results["evaluation"]["grid"]) == 4
    assert results["assumptions"]["note"].startswith("save rate and cost are assumptions")
    assert live["expected_loss"].is_sorted(descending=True)
    assert live["p_churn"].is_between(0, 1).all()
    assert all(1 <= len(r) <= 3 for r in live["reasons"].to_list())
    card = load_model(tmp_path).card
    assert card["trained_before"] == "2011-06-01"
    assert card["provenance"]["data_sha256"] == "a" * 64


def test_unfitted_gbm_refuses() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        GBM(seed=0).export()
    with pytest.raises(RuntimeError, match="fit"):
        GBM(seed=0).contributions(pl.DataFrame())
