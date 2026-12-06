"""Run the Auditor on planted-leak variants and clean resamples; summarise what it catches.

Every replicate draws a customer subsample (without replacement). The clean table and every leak
variant of replicate ``i`` share that subsample, the cross-validation folds and the shuffle-test
seed, so the inflation a leak causes is measured as a paired difference.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime, time
from typing import Any

import numpy as np
import polars as pl

from retention.audit.autopsy import provenance
from retention.audit.checks import (
    CheckResult,
    Status,
    duplicate_keys,
    feature_provenance,
    label_derivation,
    point_in_time,
    refund_dating,
    shuffle_test,
    single_feature_oracle,
    too_good,
    window_overlap,
)
from retention.bench.leakage.variants import (
    EVAL_COLUMNS,
    GENERATORS,
    Base,
    Variant,
    clean,
    make_base,
)
from retention.config import LEAK_TYPES, AuditConfig, LeakageBenchConfig, StudyConfig
from retention.eval.metrics import capture_at_k
from retention.eval.protocol import snapshot
from retention.ml import FloatArray, fit_lightgbm, roc_auc, stratified_folds

CHECKS_BEFORE: tuple[str, ...] = (
    "label_derivation",
    "single_feature_oracle",
    "point_in_time",
    "window_overlap",
    "shuffle_test",
    "too_good_to_be_true",
)
ADDED_CHECKS: tuple[str, ...] = ("duplicate_keys", "feature_provenance", "refund_dating")
CHECKS_AFTER: tuple[str, ...] = (*CHECKS_BEFORE, *ADDED_CHECKS)
BootRng = np.random.Generator


def _seed(study_seed: int, *key: int) -> int:
    return int(np.random.SeedSequence(study_seed, spawn_key=key).generate_state(1)[0])


def cv_scores(v: Variant, folds: int, budget: float, seed: int) -> tuple[float, float]:
    """Out-of-fold ROC-AUC and lost-revenue capture a pipeline would report for itself."""
    x = v.features.drop("customer_id").cast(pl.Float64).to_numpy().astype(np.float64)
    y = v.label
    value = v.table["value_at_risk"].to_numpy().astype(np.float64)
    p = np.zeros(y.size)
    for train, test in stratified_folds(y, folds, seed):
        p[test] = fit_lightgbm(x[train], y[train], seed).proba(x[test])
    return roc_auc(y, p), capture_at_k(value * y, p * value, budget)


def audit_variant(
    v: Variant,
    cutoff: datetime,
    cfg: AuditConfig,
    gate: AuditConfig,
    auc: float,
    seed: int,
    registered: Sequence[str],
) -> list[CheckResult]:
    """Every check, as the Auditor would run it on this pipeline."""
    f, y = v.features, v.label
    return [
        label_derivation(f, y, cfg),
        single_feature_oracle(f, y, cfg),
        point_in_time(f, v.tx, cutoff, v.builder),
        window_overlap(cutoff, *v.label_window),
        shuffle_test(f, y, cfg, seed),
        too_good("cross-validated ROC-AUC", auc, gate),
        duplicate_keys(f),
        feature_provenance(f, registered),
        refund_dating(v.tx, cfg),
    ]


def _record(
    v: Variant, replicate: int, cutoff: datetime, cfg: AuditConfig, gate: AuditConfig,
    lcfg: LeakageBenchConfig, seed: int, registered: Sequence[str],
) -> dict[str, Any]:  # fmt: skip
    auc, capture = cv_scores(v, lcfg.cv_folds, lcfg.budget, seed)
    results = audit_variant(v, cutoff, cfg, gate, auc, seed, registered)
    return {
        "leak": v.leak,
        "strength": v.strength,
        "replicate": replicate,
        "failed": [r.check for r in results if r.status is Status.FAIL],
        "warned": [r.check for r in results if r.status is Status.WARN],
        "roc_auc": round(auc, 6),
        "capture": round(capture, 6),
    }


def run_replicates(
    tx: pl.DataFrame,
    study: StudyConfig,
    cfg: AuditConfig,
    too_good_auc: float,
    lcfg: LeakageBenchConfig,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Audit ``clean_resamples`` clean tables and ``replicates`` copies of every variant."""
    cutoff = datetime.combine(lcfg.cutoff, time())
    full = snapshot(tx, cutoff, study.horizon_days)
    features = [c for c in full.columns if c not in ("lost_value", "observed", "duration")]
    full = full.select([c for c in features if c != "snapshot"])
    ids = full["customer_id"]
    gate = replace(cfg, too_good=too_good_auc)
    n_sub = round(lcfg.subsample * ids.len())
    records: list[dict[str, Any]] = []
    for i in range(lcfg.clean_resamples):
        rng = np.random.default_rng(_seed(study.seed, i))
        pick = np.sort(rng.choice(ids.len(), size=n_sub, replace=False))
        base: Base = make_base(tx, full, ids.gather(pick), cutoff, study.horizon_days)
        seed = _seed(study.seed, i, 0)
        records.append(_record(clean(base), i, cutoff, cfg, gate, lcfg, seed, base.feature_cols))
        if i >= lcfg.replicates:
            continue
        for k, leak in enumerate(LEAK_TYPES, start=1):
            for strength in lcfg.strengths.get(leak, ()):
                v = GENERATORS[leak](base, strength, _seed(study.seed, i, k))
                records.append(_record(v, i, cutoff, cfg, gate, lcfg, seed, base.feature_cols))
        if progress is not None:
            progress(f"replicate {i + 1}/{lcfg.replicates} done")
    return records


# ---------------------------------------------------------------- summaries
def _boot_mean(values: FloatArray, n_boot: int, rng: BootRng) -> dict[str, Any]:
    idx = rng.integers(0, values.size, (n_boot, values.size))
    means = values[idx].mean(axis=1)
    return {
        "mean": round(float(values.mean()), 4),
        "ci95": [round(float(np.quantile(means, 0.025)), 4),
                 round(float(np.quantile(means, 0.975)), 4)],
    }  # fmt: skip


def _detected(rec: dict[str, Any], checks: Sequence[str]) -> bool:
    return any(c in checks for c in rec["failed"])


def _first_caught(rates: Sequence[float], catch_rate: float) -> int:
    """Index of the weakest strength caught; ``len(rates)`` when none is."""
    return next((j for j, r in enumerate(rates) if r >= catch_rate), len(rates))


def _min_strength(
    flags: FloatArray, strengths: Sequence[float], catch_rate: float, n_boot: int, rng: BootRng
) -> dict[str, Any]:
    """Weakest strength caught, with a bootstrap 95% interval over replicates.

    ``flags`` is replicates x strengths (1 = detected). Replicates are resampled as whole rows
    because strengths of one replicate share their random numbers.
    """
    point = _first_caught(flags.mean(axis=0).tolist(), catch_rate)
    idx = rng.integers(0, flags.shape[0], (n_boot, flags.shape[0]))
    boots = [_first_caught(flags[row].mean(axis=0).tolist(), catch_rate) for row in idx]
    lo, hi = np.quantile(boots, [0.025, 0.975], method="inverted_cdf")

    def at(j: float) -> float | None:
        return strengths[int(j)] if int(j) < len(strengths) else None

    return {"strength": at(point), "ci95": [at(lo), at(hi)]}


def summarise(records: list[dict[str, Any]], lcfg: LeakageBenchConfig, seed: int) -> dict[str, Any]:
    """Summarise detection, false alarms, weakest strength caught and inflation (95% CIs)."""
    rng = np.random.default_rng(_seed(seed, 999_999))
    cleans = [r for r in records if r["leak"] == "clean"]
    base_auc = {r["replicate"]: r["roc_auc"] for r in cleans}
    base_cap = {r["replicate"]: r["capture"] for r in cleans}

    def rate(recs: list[dict[str, Any]], checks: Sequence[str]) -> dict[str, Any]:
        return _boot_mean(
            np.array([_detected(r, checks) for r in recs], dtype=np.float64), lcfg.n_boot, rng
        )

    clean_summary = {
        "resamples": len(cleans),
        "false_alarm_before": rate(cleans, CHECKS_BEFORE),
        "false_alarm_after": rate(cleans, CHECKS_AFTER),
        "fail_rate_by_check": {
            c: round(float(np.mean([c in r["failed"] for r in cleans])), 4) for c in CHECKS_AFTER
        },
        "warn_rate_by_check": {
            c: round(float(np.mean([c in r["warned"] for r in cleans])), 4) for c in CHECKS_AFTER
        },
        "roc_auc": _boot_mean(np.array([r["roc_auc"] for r in cleans]), lcfg.n_boot, rng),
        "capture": _boot_mean(np.array([r["capture"] for r in cleans]), lcfg.n_boot, rng),
    }

    variants: list[dict[str, Any]] = []
    min_strength: dict[str, dict[str, Any]] = {}
    for leak, strengths in lcfg.strengths.items():
        groups = [
            sorted(
                (r for r in records if r["leak"] == leak and r["strength"] == s),
                key=lambda r: r["replicate"],
            )
            for s in strengths
        ]
        for s, recs in zip(strengths, groups, strict=True):
            d_auc = np.array([r["roc_auc"] - base_auc[r["replicate"]] for r in recs])
            d_cap = np.array([r["capture"] - base_cap[r["replicate"]] for r in recs])
            variants.append(
                {
                    "leak": leak,
                    "strength": s,
                    "replicates": len(recs),
                    "detected_before": rate(recs, CHECKS_BEFORE),
                    "detected_after": rate(recs, CHECKS_AFTER),
                    "fail_rate_by_check": {
                        c: round(float(np.mean([c in r["failed"] for r in recs])), 4)
                        for c in CHECKS_AFTER
                    },
                    "roc_auc_inflation": _boot_mean(d_auc, lcfg.n_boot, rng),
                    "capture_inflation": _boot_mean(d_cap, lcfg.n_boot, rng),
                }
            )
        per_check: dict[str, Any] = {}
        for name, checks in (
            *((c, (c,)) for c in CHECKS_AFTER),
            ("any_before", CHECKS_BEFORE),
            ("any_after", CHECKS_AFTER),
        ):
            flags = np.array(
                [[_detected(r, checks) for r in recs] for recs in groups], dtype=np.float64
            ).T
            per_check[name] = _min_strength(flags, strengths, lcfg.catch_rate, lcfg.n_boot, rng)
        min_strength[leak] = per_check

    def misses(key: str) -> list[dict[str, Any]]:
        return [
            {
                "leak": v["leak"],
                "strength": v["strength"],
                "detected": v[key]["mean"],
                "roc_auc_inflation": v["roc_auc_inflation"],
                "capture_inflation": v["capture_inflation"],
            }
            for v in variants
            if v[key]["mean"] < lcfg.catch_rate
            and (
                v["roc_auc_inflation"]["ci95"][0] > lcfg.material_auc
                or v["capture_inflation"]["ci95"][0] > lcfg.material_capture
            )
        ]

    return {
        "clean": clean_summary,
        "variants": variants,
        "smallest_strength_caught": min_strength,
        "material_misses_before": misses("detected_before"),
        "material_misses_after": misses("detected_after"),
    }


def run_leakage_bench(
    tx: pl.DataFrame,
    study: StudyConfig,
    cfg: AuditConfig,
    too_good_auc: float,
    lcfg: LeakageBenchConfig,
    data_sha256: str,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run every replicate and return the JSON-ready result."""
    records = run_replicates(tx, study, cfg, too_good_auc, lcfg, progress)
    return {
        "protocol": {
            "cutoff": lcfg.cutoff.isoformat(),
            "horizon_days": study.horizon_days,
            "subsample": lcfg.subsample,
            "clean_resamples": lcfg.clean_resamples,
            "replicates": lcfg.replicates,
            "cv_folds": lcfg.cv_folds,
            "budget": lcfg.budget,
            "catch_rate": lcfg.catch_rate,
            "n_boot": lcfg.n_boot,
            "too_good_auc": too_good_auc,
            "strengths": {k: list(v) for k, v in lcfg.strengths.items()},
            "checks_before": list(CHECKS_BEFORE),
            "checks_after": list(CHECKS_AFTER),
            "model": "LightGBM, out-of-fold predictions",
            "eval_columns": list(EVAL_COLUMNS),
        },
        "summary": summarise(records, lcfg, study.seed),
        "records": records,
        "provenance": provenance(study.seed, data_sha256),
    }


# ---------------------------------------------------------------- markdown
LEAK_NAMES = {
    "label_proxy": ("Label proxy with an innocent name", "correlation"),
    "lifetime_aggregates": ("Aggregates that read past the cutoff", "days"),
    "window_overlap": ("Label window overlaps feature window", "days"),
    "duplicate_join": ("Customers duplicated by a bad join", "share"),
    "target_encoding": ("Target encoding fitted on all labels", "smoothing m"),
    "backdated_refunds": ("Refunds back-dated to the order", "share"),
}


def _pct(x: float) -> str:
    return f"{x:.0%}"


def _ci_pct(d: dict[str, Any]) -> str:
    lo, hi = d["ci95"]
    return f"{_pct(d['mean'])} [{_pct(lo)}, {_pct(hi)}]"


def _ci_num(d: dict[str, Any]) -> str:
    lo, hi = d["ci95"]
    return f"{d['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _s(x: float | None) -> str:
    return "not caught" if x is None else f"{x:g}"


def to_markdown(result: dict[str, Any]) -> str:
    """Render the result as the report in results/."""
    p, s, prov = result["protocol"], result["summary"], result["provenance"]
    c = s["clean"]
    n = p["replicates"]
    added = [k for k in p["checks_after"] if k not in p["checks_before"]]
    lines = [
        "# Leakage benchmark v1",
        "",
        "How often the Leakage Auditor catches leaks planted, by type and strength, in the real"
        f" feature table at {p['cutoff']}. Each of {n} replicates audits a random"
        f" {_pct(p['subsample'])} of customers; {p['clean_resamples']} clean resamples measure"
        " false alarms. A leak counts as detected when any check fails. Intervals are bootstrap"
        f" 95% over replicates. With {n} replicates a bootstrap interval collapses at 0% and"
        f" 100%; {n}/{n} detections still bound the true rate below only at"
        f" {0.05 ** (1 / n):.0%} (exact one-sided 95%).",
        "",
        f"Checks before: {', '.join(p['checks_before'])}. Added after the misses below were"
        f" reported: {', '.join(added) or 'none'}.",
        "",
        "## Clean data",
        "",
        f"- False alarms, original checks: {_ci_pct(c['false_alarm_before'])}"
        f" of {c['resamples']} resamples.",
        f"- False alarms, with added checks: {_ci_pct(c['false_alarm_after'])}.",
        f"- Cross-validated ROC-AUC {c['roc_auc']['mean']:.3f},"
        f" lost revenue caught at {_pct(p['budget'])} {_pct(c['capture']['mean'])}.",
        "",
        "| Check | Fails | Warns |",
        "|---|---|---|",
        *(
            f"| {k} | {_pct(c['fail_rate_by_check'][k])} | {_pct(c['warn_rate_by_check'][k])} |"
            for k in p["checks_after"]
        ),
        "",
        "## Detection and inflation",
        "",
        "Inflation is the leaky pipeline's own cross-validated score minus the clean score on the"
        " same customers and folds: what a reader of its report would be misled by.",
        "",
        "| Leak | Strength | Detected (before) | Detected (after) | Caught by | ROC-AUC inflation"
        f" | Lost revenue caught @{_pct(p['budget'])} inflation |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in s["variants"]:
        name, unit = LEAK_NAMES[v["leak"]]
        by = ", ".join(
            f"{k} {_pct(r)}" for k, r in v["fail_rate_by_check"].items() if r > 0
        )  # fmt: skip
        lines.append(
            f"| {name} | {unit} {v['strength']:g} | {_ci_pct(v['detected_before'])}"
            f" | {_ci_pct(v['detected_after'])} | {by or '-'}"
            f" | {_ci_num(v['roc_auc_inflation'])} | {_ci_num(v['capture_inflation'])} |"
        )
    lines += [
        "",
        "## Weakest strength each check catches",
        "",
        f"Weakest tested strength at which a check fails in at least {_pct(p['catch_rate'])} of"
        " replicates, with its bootstrap 95% interval.",
        "",
        "| Check | " + " | ".join(LEAK_NAMES[k][0] for k in p["strengths"]) + " |",
        "|---|" + "---|" * len(p["strengths"]),
    ]
    for check in (*p["checks_after"], "any_before", "any_after"):
        cells: list[str] = []
        for leak in p["strengths"]:
            m = s["smallest_strength_caught"][leak][check]
            lo, hi = m["ci95"]
            cells.append(
                "-"
                if m["strength"] is None and lo is None
                else f"{_s(m['strength'])} [{_s(lo)}, {_s(hi)}]"
            )
        label = {"any_before": "**any check, before**", "any_after": "**any check, after**"}
        lines.append(f"| {label.get(check, check)} | " + " | ".join(cells) + " |")
    for key, title in (
        ("material_misses_before", "Misses that matter, original checks"),
        ("material_misses_after", "Misses that matter, with added checks"),
    ):
        lines += ["", f"## {title}", ""]
        rows = s[key]
        if not rows:
            lines.append("None.")
            continue
        lines += [
            "Detected in fewer than"
            f" {_pct(p['catch_rate'])} of replicates, with an inflation interval above the"
            " materiality threshold.",
            "",
            "| Leak | Strength | Detected | ROC-AUC inflation | Capture inflation |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {LEAK_NAMES[r['leak']][0]} | {r['strength']:g} | {_pct(r['detected'])}"
            f" | {_ci_num(r['roc_auc_inflation'])} | {_ci_num(r['capture_inflation'])} |"
            for r in rows
        ]
    lines += [
        "",
        "## Provenance",
        "",
        f"Seed {prov['seed']} · data sha256 `{prov['data_sha256']}` · commit"
        f" `{prov['git_commit']}`{' (dirty tree)' if prov['git_dirty'] else ''} · Python"
        f" {prov['python']} · "
        + ", ".join(f"{k} {v}" for k, v in sorted(prov["libraries"].items())),
        "",
        "Design and limits: [ADR 0010](../docs/adr/0010-leakage-bench.md).",
        "",
    ]
    return "\n".join(lines)
