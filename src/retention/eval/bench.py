"""RetentionBench: four model families, rolling cutoffs, metrics in money and calibration.

The Leakage Auditor runs on every test fold before any model is scored; a failed check, or a
model that scores implausibly well, stops the run instead of writing results.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl

from retention.audit.autopsy import provenance
from retention.audit.checks import (
    Status,
    duplicate_keys,
    feature_provenance,
    label_derivation,
    point_in_time,
    refund_dating,
    single_feature_oracle,
    window_overlap,
)
from retention.config import AuditConfig, BenchConfig, StudyConfig
from retention.eval import metrics as m
from retention.eval.protocol import Fold, make_folds, snapshot, training_set
from retention.features.build import build
from retention.ml import average_precision, roc_auc
from retention.models.base import ChurnModel
from retention.models.bgnbd import BGNBD
from retention.models.gbm import GBM
from retention.models.rule import RecencyRule, ValueOnly
from retention.models.survival import Survival

BASELINE = "recency_rule"
N_BOOT = 500
REFERENCES = ("value_only",)


class BenchStoppedError(RuntimeError):
    """Raised when the audit fails or a score trips the too-good alarm."""


@dataclass(frozen=True, slots=True)
class FoldResult:
    """Scores of every model on one test cutoff."""

    cutoff: str
    n_customers: int
    churn_rate: float
    lost_value_total: float
    scores: dict[str, dict[str, float]]
    top_lists: dict[str, set[int]]
    audit: list[dict[str, str]]
    gain_ci: dict[str, list[float]]


def default_models(study: StudyConfig) -> list[Callable[[], ChurnModel]]:
    """Fresh instances of the four model families, in report order."""
    return [
        ValueOnly,
        RecencyRule,
        lambda: BGNBD(study.horizon_days),
        lambda: GBM(study.seed),
        lambda: Survival(study.horizon_days),
    ]


def _audit_fold(
    test: pl.DataFrame, tx: pl.DataFrame, fold: Fold, study: StudyConfig, cfg: AuditConfig
) -> list[dict[str, str]]:
    registered = build(tx.head(0), fold.test_cutoff).columns
    features = test.select(registered)
    y = test["churned"].to_numpy()
    results = [
        label_derivation(features, y, cfg),
        single_feature_oracle(features, y, cfg),
        point_in_time(features, tx, fold.test_cutoff, build),
        window_overlap(
            fold.test_cutoff,
            fold.test_cutoff,
            fold.test_cutoff + timedelta(days=study.horizon_days),
        ),
        duplicate_keys(features),
        feature_provenance(features, registered),
        refund_dating(tx, cfg),
    ]
    failed = [r for r in results if r.status is Status.FAIL]
    if failed:
        msg = f"audit failed at {fold.test_cutoff:%Y-%m-%d}: " + "; ".join(
            r.summary for r in failed
        )
        raise BenchStoppedError(msg)
    return [{"check": r.check, "status": r.status.value, "summary": r.summary} for r in results]


def _score(
    test: pl.DataFrame, p: np.ndarray[Any, np.dtype[np.float64]], bench: BenchConfig
) -> dict[str, float]:
    y = test["churned"].to_numpy().astype(np.int64)
    value = test["value_at_risk"].to_numpy().astype(np.float64)
    lost = test["lost_value"].to_numpy().astype(np.float64)
    ranking = p * value  # expected lost revenue
    out = {f"capture@{int(b * 100)}": m.capture_at_k(lost, ranking, b) for b in bench.budgets}
    out |= {
        "roc_auc": roc_auc(y, p),
        "pr_auc": average_precision(y, p),
        "brier": m.brier(y, p),
        "ece": m.ece(y, p, bench.ece_bins),
    }
    return {k: round(v, 6) for k, v in out.items()}


def run_fold(
    tx: pl.DataFrame,
    fold: Fold,
    study: StudyConfig,
    bench: BenchConfig,
    audit_cfg: AuditConfig,
    models: list[Callable[[], ChurnModel]],
) -> FoldResult:
    """Train every model on the fold's training snapshots and score it on the test cutoff."""
    train = training_set(tx, fold, study.horizon_days)
    test = snapshot(tx, fold.test_cutoff, study.horizon_days)
    audit = _audit_fold(test, tx, fold, study, audit_cfg)
    scores: dict[str, dict[str, float]] = {}
    tops: dict[str, set[int]] = {}
    rankings: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}
    ids = test["customer_id"].to_numpy()
    value = test["value_at_risk"].to_numpy().astype(np.float64)
    for make in models:
        model = make()
        model.fit(train)
        p = np.clip(model.predict(test), 0.0, 1.0)
        scores[model.name] = _score(test, p, bench)
        if scores[model.name]["roc_auc"] > bench.too_good_auc:
            msg = (
                f"{model.name} scored ROC-AUC {scores[model.name]['roc_auc']:.3f} at "
                f"{fold.test_cutoff:%Y-%m-%d}, above the {bench.too_good_auc} ceiling;"
                " run the Auditor"
            )
            raise BenchStoppedError(msg)
        rankings[model.name] = p * value
        tops[model.name] = {int(ids[i]) for i in m.top_k_index(p * value, min(bench.budgets))}
    lost = test["lost_value"].to_numpy().astype(np.float64)
    gain_ci: dict[str, list[float]] = {}
    if BASELINE in rankings:
        for name, ranking in rankings.items():
            if name != BASELINE:
                lo, hi = m.paired_bootstrap_ci(
                    lost, ranking, rankings[BASELINE], min(bench.budgets), N_BOOT, study.seed
                )
                gain_ci[name] = [round(lo, 4), round(hi, 4)]
    return FoldResult(
        cutoff=fold.test_cutoff.date().isoformat(),
        n_customers=test.height,
        churn_rate=round(float(test["churned"].mean()), 6),  # type: ignore[arg-type]
        lost_value_total=round(float(test["lost_value"].sum()), 2),
        scores=scores,
        top_lists=tops,
        audit=audit,
        gain_ci=gain_ci,
    )


def summarise(folds: list[FoldResult], budget_key: str) -> dict[str, Any]:
    """Mean and spread per model, list stability, and the verdict against the recency rule."""
    names = list(folds[0].scores)
    summary: dict[str, Any] = {}
    for name in names:
        keys = folds[0].scores[name].keys()
        summary[name] = {
            k: {
                "mean": round(float(np.mean([f.scores[name][k] for f in folds])), 6),
                "std": round(float(np.std([f.scores[name][k] for f in folds])), 6),
            }
            for k in keys
        }
        lists = [f.top_lists[name] for f in folds]
        for key, overlap in (("top_list_jaccard", m.jaccard), ("top_list_kept", m.share_kept)):
            summary[name][key] = [round(overlap(a, b), 4) for a, b in itertools.pairwise(lists)]
    verdict: dict[str, Any] = {"metric": budget_key, "baseline": BASELINE, "models": {}}
    for name in names:
        if name == BASELINE or name in REFERENCES:
            continue
        diffs = [f.scores[name][budget_key] - f.scores[BASELINE][budget_key] for f in folds]
        wins = sum(d > 0 for d in diffs)
        ci_above_zero = sum(f.gain_ci[name][0] > 0 for f in folds if name in f.gain_ci)
        verdict["models"][name] = {
            "folds_won": wins,
            "folds": len(folds),
            "mean_difference": round(float(np.mean(diffs)), 6),
            "folds_with_95ci_above_zero": ci_above_zero,
            "beats_baseline": ci_above_zero == len(folds),
        }
    beaters = [n for n, v in verdict["models"].items() if v["beats_baseline"]]
    verdict["statement"] = (
        f"{', '.join(beaters)} beat the tuned recency rule on {budget_key} in every fold"
        " (paired bootstrap 95% CI of the gain above zero)."
        if beaters
        else f"No model beats the tuned recency rule on {budget_key} in every fold"
        " with a 95% CI above zero."
    )
    ref = REFERENCES[0]
    if ref in names:
        verdict["value_only_" + budget_key] = round(
            float(np.mean([f.scores[ref][budget_key] for f in folds])), 6
        )
    summary["verdict"] = verdict
    return summary


def run_bench(
    tx: pl.DataFrame,
    study: StudyConfig,
    bench: BenchConfig,
    audit_cfg: AuditConfig,
    data_sha256: str,
    models: list[Callable[[], ChurnModel]] | None = None,
) -> dict[str, Any]:
    """Run every fold and return the full, JSON-ready results."""
    folds = make_folds(
        list(bench.test_cutoffs), bench.train_start, bench.train_step_days, study.horizon_days
    )
    makers = models or default_models(study)
    results = [run_fold(tx, f, study, bench, audit_cfg, makers) for f in folds]
    budget_key = f"capture@{int(min(bench.budgets) * 100)}"
    return {
        "protocol": {
            "horizon_days": study.horizon_days,
            "test_cutoffs": [f.test_cutoff.date().isoformat() for f in folds],
            "train_snapshots": {
                f.test_cutoff.date().isoformat(): len(f.train_cutoffs) for f in folds
            },
            "budgets": list(bench.budgets),
            "ranking": "P(churn) x value_at_risk (net spend in the horizon before the cutoff)",
        },
        "folds": [
            {
                "cutoff": r.cutoff,
                "customers": r.n_customers,
                "churn_rate": r.churn_rate,
                "lost_value_total": r.lost_value_total,
                "scores": r.scores,
                "audit": r.audit,
                "gain_over_recency_rule_95ci": r.gain_ci,
            }
            for r in results
        ],
        "summary": summarise(results, budget_key),
        "provenance": provenance(study.seed, data_sha256),
    }
