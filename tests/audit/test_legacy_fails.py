"""The original pipeline must keep failing the audit.

If this test starts failing because the legacy pipeline now *passes*, someone has "fixed" the
evidence the autopsy rests on. Revert that change; the honest pipeline lives elsewhere.
"""

from dataclasses import replace
from datetime import date

import polars as pl

from retention.audit.autopsy import audit_honest, audit_legacy, run_autopsy
from retention.audit.checks import Status
from retention.config import AuditConfig, StudyConfig


def test_legacy_pipeline_fails_at_least_two_checks(
    shop_raw: pl.DataFrame, cfg: AuditConfig
) -> None:
    report, scores = audit_legacy(shop_raw, replace(cfg, legacy_start=date(2010, 1, 1)), seed=0)
    assert len(report.failed) >= 2
    assert report.status_of("label_derivation") is Status.FAIL
    assert report.status_of("window_overlap") is Status.FAIL
    assert scores["accuracy"] >= 0.98  # the original claim reproduces


def test_honest_pipeline_passes(shop: pl.DataFrame, cfg: AuditConfig) -> None:
    report, scores = audit_honest(
        shop, StudyConfig(horizon_days=90, seed=0), replace(cfg, honest_cutoff=date(2011, 1, 1))
    )
    assert report.passed, report.to_text()
    assert scores["roc_auc"] < cfg.too_good


def test_run_autopsy_records_provenance(
    shop_raw: pl.DataFrame, shop: pl.DataFrame, cfg: AuditConfig
) -> None:
    cfg = replace(cfg, legacy_start=date(2010, 1, 1), honest_cutoff=date(2011, 1, 1))
    result = run_autopsy(shop_raw, shop, StudyConfig(horizon_days=90, seed=0), cfg, "a" * 64)
    prov = result.scores["provenance"]
    assert prov["data_sha256"] == "a" * 64
    assert set(prov["libraries"]) >= {"polars", "scikit-learn"}
    assert result.legacy.to_dict()["passed"] is False
    assert "FAIL" in result.legacy.to_text()
