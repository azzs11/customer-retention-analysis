from datetime import date
from typing import Any

import polars as pl
import pytest

from retention.bench.leakage.run import CHECKS_BEFORE, run_leakage_bench, to_markdown
from retention.config import AuditConfig, LeakageBenchConfig
from tests.bench.conftest import STUDY

SMALL = LeakageBenchConfig(
    cutoff=date(2011, 1, 1),
    subsample=0.8,
    clean_resamples=3,
    replicates=2,
    cv_folds=3,
    budget=0.1,
    catch_rate=0.9,
    n_boot=20,
    material_auc=0.01,
    material_capture=0.01,
    strengths={
        "label_proxy": (0.3, 0.95),
        "lifetime_aggregates": (30.0,),
        "window_overlap": (7.0,),
        "duplicate_join": (0.2,),
        "target_encoding": (0.0,),
        "backdated_refunds": (1.0,),
    },
)


@pytest.fixture(scope="module")
def result(tx: pl.DataFrame, audit_cfg: AuditConfig) -> dict[str, Any]:
    return run_leakage_bench(tx, STUDY, audit_cfg, 0.95, SMALL, "a" * 64)


def test_every_variant_and_clean_resample_is_audited(result: dict[str, Any]) -> None:
    recs = result["records"]
    assert sum(r["leak"] == "clean" for r in recs) == 3
    assert len(recs) == 3 + 2 * 7
    assert result["summary"]["clean"]["resamples"] == 3
    assert len(result["summary"]["variants"]) == 7


def test_planted_leaks_with_a_certain_signal_are_caught(result: dict[str, Any]) -> None:
    by = {(v["leak"], v["strength"]): v for v in result["summary"]["variants"]}
    assert by[("lifetime_aggregates", 30.0)]["fail_rate_by_check"]["point_in_time"] == 1.0
    assert by[("window_overlap", 7.0)]["fail_rate_by_check"]["window_overlap"] == 1.0
    assert by[("label_proxy", 0.95)]["detected_before"]["mean"] == 1.0
    assert by[("duplicate_join", 0.2)]["fail_rate_by_check"]["duplicate_keys"] == 1.0
    assert by[("target_encoding", 0.0)]["fail_rate_by_check"]["feature_provenance"] == 1.0
    assert by[("backdated_refunds", 1.0)]["fail_rate_by_check"]["refund_dating"] == 1.0
    assert result["summary"]["smallest_strength_caught"]["lifetime_aggregates"]["point_in_time"][
        "strength"
    ] == 30.0  # fmt: skip


def test_clean_resamples_do_not_fail_structural_checks(result: dict[str, Any]) -> None:
    rates = result["summary"]["clean"]["fail_rate_by_check"]
    assert rates["point_in_time"] == rates["window_overlap"] == 0.0
    assert rates["duplicate_keys"] == rates["feature_provenance"] == rates["refund_dating"] == 0.0
    assert set(rates) >= set(CHECKS_BEFORE)


def test_report_renders_and_rerun_is_identical(
    tx: pl.DataFrame, audit_cfg: AuditConfig, result: dict[str, Any]
) -> None:
    md = to_markdown(result)
    assert md.startswith("# Leakage benchmark v1")
    assert "## Weakest strength each check catches" in md
    again = run_leakage_bench(tx, STUDY, audit_cfg, 0.95, SMALL, "a" * 64)
    assert {k: v for k, v in again.items() if k != "provenance"} == {
        k: v for k, v in result.items() if k != "provenance"
    }
