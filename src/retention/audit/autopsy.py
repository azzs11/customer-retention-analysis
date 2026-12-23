"""Case 001: reproduce the original 100% claim, audit it, and redo the task honestly."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from importlib.metadata import version
from typing import Any

import numpy as np
import polars as pl

from retention.audit.checks import (
    TEMPORAL,
    CheckResult,
    Status,
    label_derivation,
    point_in_time,
    shuffle_test,
    single_feature_oracle,
    too_good,
    window_overlap,
)
from retention.audit.report import AuditReport
from retention.config import AuditConfig, StudyConfig
from retention.eval.labels import churn_labels
from retention.features.build import build
from retention.legacy.pipeline import LEGACY_FEATURES, SPLIT_SEED, run_legacy
from retention.ml import accuracy, fit_forest, roc_auc, split

_LIBS = ("polars", "duckdb", "scikit-learn", "numpy")


@dataclass(frozen=True, slots=True)
class Autopsy:
    """Both pipelines, their scores and their audit reports."""

    legacy: AuditReport
    honest: AuditReport
    scores: dict[str, Any]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def provenance(seed: int, data_sha256: str) -> dict[str, Any]:
    """Return what is needed to trace a result back to its inputs."""
    return {
        "seed": seed,
        "data_sha256": data_sha256,
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        # A dirty tree means the commit alone does not reproduce this result. Files in results/ are
        # outputs, so writing one of them does not make the next one's inputs dirty.
        "git_dirty": bool(
            _git(
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ":(top)",
                ":(top,exclude)results",
            )
        ),
        "python": platform.python_version(),
        "libraries": {lib: version(lib) for lib in _LIBS},
    }


def audit_legacy(
    raw: pl.DataFrame, cfg: AuditConfig, seed: int
) -> tuple[AuditReport, dict[str, Any]]:
    """Run the original pipeline on its original year of data and audit it."""
    start = datetime.combine(cfg.legacy_start, time())
    run = run_legacy(raw.filter(pl.col("InvoiceDate") >= start))
    x = run.rfm.select("customer_id", *LEGACY_FEATURES)
    y = run.rfm["Churned"].to_numpy()
    results: tuple[CheckResult, ...] = (
        label_derivation(x, y, cfg),
        single_feature_oracle(x, y, cfg),
        CheckResult(
            "point_in_time",
            Status.SKIP,
            "Features use every row up to the snapshot, so there is no later data for them to "
            "leak; the time problem is in the label (see window_overlap).",
            TEMPORAL,
        ),
        window_overlap(run.snapshot, None, None),
        shuffle_test(x, y, cfg, seed),
        too_good("held-out accuracy", run.accuracy, cfg),
    )
    scores = {
        "customers": run.rfm.height,
        "churned": int(y.sum()),
        "churn_rate": round(float(y.mean()), 4),
        "snapshot": run.snapshot.isoformat(),
        "accuracy": round(run.accuracy, 4),
        "roc_auc": round(run.roc_auc, 4),
        "feature_importances": run.importances,
    }
    return AuditReport("legacy (original pipeline)", results), scores


def audit_honest(
    clean: pl.DataFrame, study: StudyConfig, cfg: AuditConfig
) -> tuple[AuditReport, dict[str, Any]]:
    """Redo the task: features before a cutoff, label from the window after it."""
    cutoff = datetime.combine(cfg.honest_cutoff, time())
    label_end = cutoff + timedelta(days=study.horizon_days)
    features = build(clean, cutoff)
    labels = churn_labels(clean, features["customer_id"], cutoff, study.horizon_days)
    y = labels["churned"].to_numpy().astype(np.int64)
    x = features.drop("customer_id").cast(pl.Float64).to_numpy().astype(np.float64)
    x_tr, x_te, y_tr, y_te = split(x, y, SPLIT_SEED)
    forest = fit_forest(x_tr, y_tr, SPLIT_SEED)
    proba = forest.proba(x_te)
    acc = accuracy(y_te, (proba >= 0.5).astype(np.int64))
    auc = roc_auc(y_te, proba)
    recency_col = features.columns.index("recency_days") - 1
    recency_auc = roc_auc(y_te, x_te[:, recency_col])
    results = (
        label_derivation(features, y, cfg),
        single_feature_oracle(features, y, cfg),
        point_in_time(features, clean, cutoff, build),
        window_overlap(cutoff, cutoff, label_end),
        shuffle_test(features, y, cfg, study.seed),
        too_good("held-out ROC-AUC", auc, cfg),
    )
    majority = max(float(y_te.mean()), 1.0 - float(y_te.mean()))
    scores = {
        "cutoff": cutoff.isoformat(),
        "label_window_end": label_end.isoformat(),
        "customers": features.height,
        "churned": int(y.sum()),
        "churn_rate": round(float(y.mean()), 4),
        "accuracy": round(acc, 4),
        "majority_class_accuracy": round(majority, 4),
        "roc_auc": round(auc, 4),
        "recency_only_roc_auc": round(recency_auc, 4),
        "feature_importances": dict(
            zip(
                features.columns[1:],
                (round(float(v), 4) for v in forest.importances),
                strict=True,
            )
        ),
    }
    return AuditReport("honest (point-in-time, forward label)", results), scores


def run_autopsy(
    raw: pl.DataFrame, clean: pl.DataFrame, study: StudyConfig, cfg: AuditConfig, data_sha256: str
) -> Autopsy:
    """Reproduce, audit and redo; return everything needed for results/autopsy.json."""
    legacy, legacy_scores = audit_legacy(raw, cfg, study.seed)
    honest, honest_scores = audit_honest(clean, study, cfg)
    return Autopsy(
        legacy,
        honest,
        {
            "legacy": legacy_scores,
            "honest": honest_scores,
            "provenance": provenance(study.seed, data_sha256),
        },
    )
