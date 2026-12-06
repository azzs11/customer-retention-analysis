"""The Leakage Auditor: checks that a feature table and label are free of target and time leakage.

Each check returns a :class:`CheckResult` with a status, a plain-language summary, the leakage
type in the Kapoor & Narayanan (2023) taxonomy, and the evidence behind the verdict.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from retention.config import AuditConfig
from retention.ml import FloatArray, IntArray, fit_forest, roc_auc, stratified_folds

FeatureBuilder = Callable[[pl.DataFrame, datetime], pl.DataFrame]

ILLEGITIMATE_FEATURE = "L2: model uses an illegitimate feature"
TEMPORAL = "L3.1: temporal leakage"
NON_INDEPENDENCE = "L1.4/L3.2: duplicates or non-independence across the split"
SYMPTOM = "symptom: implausible performance"


class Status(StrEnum):
    """Outcome of one check."""

    PASS = "PASS"  # noqa: S105 - a status, not a password
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Verdict of one check, with the evidence that supports it."""

    check: str
    status: Status
    summary: str
    leakage_type: str
    evidence: dict[str, Any] = field(default_factory=dict[str, Any])


def _xy(features: pl.DataFrame, label: npt.ArrayLike) -> tuple[list[str], FloatArray, IntArray]:
    cols = [c for c in features.columns if c != "customer_id"]
    x = features.select(cols).cast(pl.Float64).to_numpy()
    y = np.asarray(label, dtype=np.int64)
    if x.shape[0] != y.shape[0]:
        msg = f"features have {x.shape[0]} rows but label has {y.shape[0]}"
        raise ValueError(msg)
    return cols, x, y


def stump_balanced_accuracy(x: FloatArray, y: IntArray) -> float:
    """Best balanced accuracy of any single threshold on ``x`` (either direction), NaNs dropped."""
    keep = ~np.isnan(x)
    x, y = x[keep], y[keep]
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    # Candidate splits sit after the last occurrence of each distinct value.
    last = np.r_[xs[1:] != xs[:-1], True]
    pos_le = np.cumsum(ys)[last]
    neg_le = np.cumsum(1 - ys)[last]
    # Rule "predict 1 when x > t": TPR = (pos - pos_le)/pos, TNR = neg_le/neg.
    ba = 0.5 * ((pos - pos_le) / pos + neg_le / neg)
    return float(np.max(np.maximum(ba, 1.0 - ba)))


def label_derivation(features: pl.DataFrame, label: npt.ArrayLike, cfg: AuditConfig) -> CheckResult:
    """FAIL when one threshold on one feature reproduces the label: the feature defines it."""
    cols, x, y = _xy(features, label)
    scores = {c: round(stump_balanced_accuracy(x[:, i], y), 4) for i, c in enumerate(cols)}
    culprits = sorted(
        (c for c, s in scores.items() if s >= cfg.derivation_fail), key=lambda c: -scores[c]
    )
    if culprits:
        top = culprits[0]
        return CheckResult(
            "label_derivation",
            Status.FAIL,
            f"A single threshold on '{top}' reproduces the label with balanced accuracy "
            f"{scores[top]:.3f}; the label is (almost) a function of this feature.",
            ILLEGITIMATE_FEATURE,
            {
                "stump_balanced_accuracy": scores,
                "threshold": cfg.derivation_fail,
                "culprits": culprits,
            },
        )
    return CheckResult(
        "label_derivation",
        Status.PASS,
        "No single feature threshold reproduces the label.",
        ILLEGITIMATE_FEATURE,
        {"stump_balanced_accuracy": scores, "threshold": cfg.derivation_fail},
    )


def single_feature_oracle(
    features: pl.DataFrame, label: npt.ArrayLike, cfg: AuditConfig
) -> CheckResult:
    """Score every feature alone by ROC-AUC; one that nearly solves the task is suspicious."""
    cols, x, y = _xy(features, label)
    if y.min() == y.max():
        return CheckResult(
            "single_feature_oracle", Status.SKIP, "Label has one class.", ILLEGITIMATE_FEATURE
        )
    aucs: dict[str, float] = {}
    for i, c in enumerate(cols):
        keep = ~np.isnan(x[:, i])
        if keep.sum() < 2 or y[keep].min() == y[keep].max():
            continue
        auc = roc_auc(y[keep], x[keep, i])
        aucs[c] = round(max(auc, 1.0 - auc), 4)
    best = max(aucs, key=lambda c: aucs[c])
    status = (
        Status.FAIL
        if aucs[best] >= cfg.oracle_fail
        else Status.WARN
        if aucs[best] >= cfg.oracle_warn
        else Status.PASS
    )
    summary = (
        f"'{best}' alone reaches ROC-AUC {aucs[best]:.3f}."
        if status is not Status.PASS
        else f"Strongest single feature is '{best}' (ROC-AUC {aucs[best]:.3f}); none is an oracle."
    )
    return CheckResult(
        "single_feature_oracle",
        status,
        summary,
        ILLEGITIMATE_FEATURE,
        {"auc": aucs, "warn": cfg.oracle_warn, "fail": cfg.oracle_fail},
    )


def point_in_time(
    features: pl.DataFrame, transactions: pl.DataFrame, cutoff: datetime, builder: FeatureBuilder
) -> CheckResult:
    """Recompute features from rows strictly before ``cutoff`` only; any difference is a leak."""
    honest = builder(transactions.filter(pl.col("invoice_ts") < cutoff), cutoff)
    joined = features.join(honest, on="customer_id", how="full", suffix="__pit", coalesce=True)
    extra = (
        joined.filter(pl.col(honest.columns[1] + "__pit").is_null()).height
        if honest.width > 1
        else 0
    )
    changed: dict[str, int] = {}
    for c in features.columns:
        if c == "customer_id" or f"{c}__pit" not in joined.columns:
            continue
        a, b = pl.col(c).cast(pl.Float64), pl.col(f"{c}__pit").cast(pl.Float64)
        differs = (a.is_null() != b.is_null()) | ((a - b).abs() > 1e-9 * (1 + b.abs()))
        n = joined.filter(differs.fill_null(value=False)).height
        if n:
            changed[c] = n
    if changed or extra:
        return CheckResult(
            "point_in_time",
            Status.FAIL,
            f"Recomputing with only pre-cutoff rows changes {sorted(changed)} and/or adds "
            f"{extra} customers seen only after the cutoff; these features used future data.",
            TEMPORAL,
            {"cutoff": cutoff.isoformat(), "rows_changed": changed, "customers_from_future": extra},
        )
    return CheckResult(
        "point_in_time",
        Status.PASS,
        "Every feature is identical when recomputed from pre-cutoff rows only.",
        TEMPORAL,
        {"cutoff": cutoff.isoformat(), "customers": features.height},
    )


def window_overlap(
    feature_end: datetime, label_start: datetime | None, label_end: datetime | None
) -> CheckResult:
    """Require the label window to begin where the observation window ends, not inside it.

    ``label_start=None`` means the label is computed from the observation window itself.
    """
    evidence: dict[str, Any] = {
        "feature_window_end": feature_end.isoformat(),
        "label_window": None
        if label_start is None or label_end is None
        else [label_start.isoformat(), label_end.isoformat()],
    }
    if label_start is None or label_end is None:
        return CheckResult(
            "window_overlap",
            Status.FAIL,
            "The label is computed from the same window as the features; nothing is forecast.",
            TEMPORAL,
            evidence,
        )
    if label_start < feature_end or label_end <= label_start:
        return CheckResult(
            "window_overlap",
            Status.FAIL,
            "The label window starts before the feature window ends (or is empty).",
            TEMPORAL,
            evidence,
        )
    return CheckResult(
        "window_overlap",
        Status.PASS,
        "The label window starts where the features stop.",
        TEMPORAL,
        evidence,
    )


def shuffle_test(
    features: pl.DataFrame, label: npt.ArrayLike, cfg: AuditConfig, seed: int
) -> CheckResult:
    """Train on labels permuted across customers; cross-validated AUC must fall to chance.

    Labels are shuffled per customer, not per row, so every row of one customer shares the same
    random label. If a customer appears more than once (a bad join, duplicated rows), its copies
    straddle the folds and a model can memorise them, lifting AUC above chance.
    """
    _, x, y = _xy(features, label)
    ids = features["customer_id"].to_numpy()
    uniq, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    rng = np.random.default_rng(seed)
    y_perm = rng.permutation(y[first])[inverse]
    aucs: list[float] = []
    for train, test in stratified_folds(y_perm, cfg.shuffle_folds, seed):
        forest = fit_forest(x[train], y_perm[train], seed)
        aucs.append(roc_auc(y_perm[test], forest.proba(x[test])))
    mean = float(np.mean(aucs))
    evidence = {
        "auc_on_shuffled_labels": round(mean, 4),
        "folds": [round(a, 4) for a in aucs],
        "rows": int(x.shape[0]),
        "customers": int(uniq.size),
    }
    if mean > 0.5 + cfg.shuffle_margin:
        return CheckResult(
            "shuffle_test",
            Status.FAIL,
            f"With shuffled labels the model still scores AUC {mean:.3f}; rows leak across folds"
            f" ({x.shape[0]} rows for {uniq.size} customers).",
            NON_INDEPENDENCE,
            evidence,
        )
    return CheckResult(
        "shuffle_test",
        Status.PASS,
        f"With shuffled labels AUC falls to {mean:.3f}, i.e. chance.",
        NON_INDEPENDENCE,
        evidence,
    )


def too_good(metric: str, value: float, cfg: AuditConfig) -> CheckResult:
    """Flag a headline metric that is implausibly high for a non-trivial task."""
    evidence = {"metric": metric, "value": round(value, 4), "ceiling": cfg.too_good}
    if value >= cfg.too_good:
        return CheckResult(
            "too_good_to_be_true",
            Status.FAIL,
            f"{metric} = {value:.3f} on a behavioural forecasting task is implausible;"
            " look for leakage.",
            SYMPTOM,
            evidence,
        )
    return CheckResult(
        "too_good_to_be_true",
        Status.PASS,
        f"{metric} = {value:.3f} is plausible.",
        SYMPTOM,
        evidence,
    )


def duplicate_keys(features: pl.DataFrame) -> CheckResult:
    """FAIL when a customer has more than one row: a join repeated keys.

    The shuffle test only notices duplicates once enough of them let a model memorise across
    folds; a direct key count catches any number.
    """
    counts = features.group_by("customer_id").len()
    repeated = counts.filter(pl.col("len") > 1)
    evidence = {
        "rows": features.height,
        "customers": counts.height,
        "customers_repeated": repeated.height,
        "extra_rows": features.height - counts.height,
    }
    if repeated.height:
        return CheckResult(
            "duplicate_keys",
            Status.FAIL,
            f"{repeated.height} customers appear more than once ({features.height} rows for"
            f" {counts.height} customers); a join repeated keys.",
            NON_INDEPENDENCE,
            evidence,
        )
    return CheckResult(
        "duplicate_keys", Status.PASS, "One row per customer.", NON_INDEPENDENCE, evidence
    )


def feature_provenance(features: pl.DataFrame, registered: Sequence[str]) -> CheckResult:
    """FAIL when a feature is not produced by the registered feature code.

    A column joined from elsewhere (a CRM field, an encoder fitted on labels) cannot be rebuilt
    from transactions, so no point-in-time check can vouch for it. A label proxy or a target
    encoding enters a table this way, and from the table alone it looks like a good feature.
    """
    unknown = [c for c in features.columns if c != "customer_id" and c not in registered]
    evidence = {"unregistered": unknown, "registered": len(registered)}
    if unknown:
        return CheckResult(
            "feature_provenance",
            Status.FAIL,
            f"{unknown} are not built by the registered feature code; their history cannot be"
            " checked.",
            ILLEGITIMATE_FEATURE,
            evidence,
        )
    return CheckResult(
        "feature_provenance",
        Status.PASS,
        "Every feature comes from the registered feature code.",
        ILLEGITIMATE_FEATURE,
        evidence,
    )


def refund_dating(transactions: pl.DataFrame, cfg: AuditConfig) -> CheckResult:
    """FAIL when too many refunds carry the exact timestamp of the purchase they refund.

    A refund happens after its order. Re-dating it to the order makes every feature "before the
    cutoff" include refunds that happened after it, and the point-in-time check cannot see this
    because the timestamps themselves now lie.
    """
    refunds = transactions.filter(pl.col("is_cancellation"))
    buys = (
        transactions.filter(~pl.col("is_cancellation"))
        .select("customer_id", "stock_code", "invoice_ts")
        .unique()
    )
    same = refunds.join(buys, on=["customer_id", "stock_code", "invoice_ts"], how="semi").height
    share = same / refunds.height if refunds.height else 0.0
    evidence = {
        "refund_lines": refunds.height,
        "stamped_at_purchase_time": same,
        "share": round(share, 4),
        "fail": cfg.refund_same_time_fail,
    }
    if share > cfg.refund_same_time_fail:
        return CheckResult(
            "refund_dating",
            Status.FAIL,
            f"{share:.1%} of refund lines carry the exact time of the purchase they refund;"
            " refunds look back-dated to the order.",
            TEMPORAL,
            evidence,
        )
    return CheckResult(
        "refund_dating",
        Status.PASS,
        f"{share:.1%} of refund lines share a purchase's timestamp; refunds are dated when they"
        " happened.",
        TEMPORAL,
        evidence,
    )
