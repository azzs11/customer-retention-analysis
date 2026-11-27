from dataclasses import replace
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl
import pytest

from retention.audit.checks import FeatureBuilder
from retention.config import AuditConfig
from retention.eval import bench as bench_mod
from retention.eval.bench import BenchStoppedError, run_bench
from retention.ml import FloatArray
from tests.bench.conftest import BENCH, STUDY

MODELS = ("value_only", "recency_rule", "bg_nbd", "lightgbm", "weibull_aft")


@pytest.fixture(scope="module")
def result(tx: pl.DataFrame, audit_cfg: AuditConfig) -> dict[str, Any]:
    return run_bench(tx, STUDY, BENCH, audit_cfg, "a" * 64)


def test_every_model_scored_on_every_fold(result: dict[str, Any]) -> None:
    assert [f["cutoff"] for f in result["folds"]] == ["2011-01-01", "2011-03-01"]
    for fold in result["folds"]:
        assert tuple(fold["scores"]) == MODELS
        for s in fold["scores"].values():
            assert 0.0 <= s["capture@10"] <= s["capture@20"] <= 1.0
            assert 0.0 <= s["brier"] <= 1.0
        assert all(a["status"] != "FAIL" for a in fold["audit"])
    assert result["folds"][0]["scores"]["value_only"]["roc_auc"] == pytest.approx(0.5)


def test_verdict_compares_against_the_recency_rule(result: dict[str, Any]) -> None:
    verdict = result["summary"]["verdict"]
    assert verdict["baseline"] == "recency_rule"
    assert set(verdict["models"]) == {"bg_nbd", "lightgbm", "weibull_aft"}
    assert "recency rule" in verdict["statement"]
    assert len(result["summary"]["lightgbm"]["top_list_jaccard"]) == 1


def test_seeded_rerun_is_identical(
    tx: pl.DataFrame, audit_cfg: AuditConfig, result: dict[str, Any]
) -> None:
    again = run_bench(tx, STUDY, BENCH, audit_cfg, "a" * 64)
    assert {k: v for k, v in again.items() if k != "provenance"} == {
        k: v for k, v in result.items() if k != "provenance"
    }


class Oracle:
    """A planted leak: a 'model' that reads the answer."""

    name = "oracle"

    def fit(self, train: pl.DataFrame) -> None:
        del train

    def predict(self, test: pl.DataFrame) -> FloatArray:
        return test["churned"].cast(pl.Float64).to_numpy().astype(np.float64)


def test_too_good_model_stops_the_run(tx: pl.DataFrame, audit_cfg: AuditConfig) -> None:
    with pytest.raises(BenchStoppedError, match=r"above the 0\.95 ceiling"):
        run_bench(
            tx,
            STUDY,
            replace(BENCH, test_cutoffs=BENCH.test_cutoffs[:1]),
            audit_cfg,
            "a" * 64,
            [Oracle],
        )


def test_failed_audit_stops_the_run(
    tx: pl.DataFrame, audit_cfg: AuditConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    real: FeatureBuilder = bench_mod.build

    def leaky(transactions: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
        out = real(transactions, cutoff)
        total = transactions.group_by("customer_id").agg(lifetime_spend=pl.col("amount").sum())
        return out.join(total, on="customer_id", how="left")

    monkeypatch.setattr(bench_mod, "build", leaky)
    monkeypatch.setattr("retention.eval.protocol.build", leaky)
    with pytest.raises(BenchStoppedError, match="audit failed"):
        run_bench(
            tx, STUDY, replace(BENCH, test_cutoffs=BENCH.test_cutoffs[:1]), audit_cfg, "a" * 64
        )


def test_models_refuse_to_predict_before_fit(tx: pl.DataFrame) -> None:
    for make in bench_mod.default_models(STUDY):
        with pytest.raises(RuntimeError, match="fit"):
            make().predict(tx.head(1))
