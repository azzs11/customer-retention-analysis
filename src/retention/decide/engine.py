"""Evaluate the contact policy where outcomes are known; score and explain the live base."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from retention.audit.autopsy import provenance
from retention.decide.budget import evaluate_policies, net_value_curve
from retention.decide.explain import top_reasons
from retention.eval import metrics as m
from retention.eval.protocol import make_folds, snapshot, training_set
from retention.features.build import build
from retention.ml import roc_auc
from retention.models.base import feature_matrix
from retention.models.gbm import GBM
from retention.models.persist import load_model, save_model


@dataclass(frozen=True, slots=True)
class DecisionConfig:
    """Settings from the ``[decision]`` table."""

    eval_cutoff: date
    live_cutoff: date
    save_rates: tuple[float, ...]
    cost_per_contact: float
    budgets: tuple[float, ...]
    reasons_per_customer: int


def _fit(
    tx: pl.DataFrame, cutoff: date, train_start: date, step: int, horizon: int, seed: int
) -> tuple[GBM, int]:
    fold = make_folds([cutoff], train_start, step, horizon)[0]
    model = GBM(seed)
    model.fit(training_set(tx, fold, horizon))
    return model, len(fold.train_cutoffs)


def evaluate(
    tx: pl.DataFrame, cfg: DecisionConfig, train_start: date, step: int, horizon: int, seed: int
) -> dict[str, Any]:
    """Score the evaluation cutoff and compare policies on what really happened next."""
    model, _ = _fit(tx, cfg.eval_cutoff, train_start, step, horizon, seed)
    test = snapshot(tx, datetime.combine(cfg.eval_cutoff, time()), horizon)
    p = model.predict(test)
    value = test["value_at_risk"].to_numpy().astype(np.float64)
    lost = test["lost_value"].to_numpy().astype(np.float64)
    y = test["churned"].to_numpy().astype(np.int64)
    grid = evaluate_policies(
        p, value, lost, list(cfg.save_rates), list(cfg.budgets), cfg.cost_per_contact
    )
    losing = [
        r
        for r in grid
        if r["plan_net_value"] < max(r["top_k_net_value"], r["top_k_active_net_value"])
    ]
    return {
        "cutoff": cfg.eval_cutoff.isoformat(),
        "customers": test.height,
        "model_metrics": {
            "roc_auc": round(roc_auc(y, p), 4),
            "capture@10": round(m.capture_at_k(lost, p * value, 0.1), 4),
            "ece": round(m.ece(y, p, 10), 4),
        },
        "grid": grid,
        "plan_beats_top_k": {
            "cells": len(grid),
            "wins_or_ties": len(grid) - len(losing),
            "losses": [{"budget": r["budget"], "save_rate": r["save_rate"]} for r in losing],
        },
    }


def score_live(
    tx: pl.DataFrame,
    cfg: DecisionConfig,
    train_start: date,
    step: int,
    horizon: int,
    seed: int,
    model_dir: Path,
    card_extra: dict[str, Any],
) -> pl.DataFrame:
    """Fit on everything before the live cutoff, save the model, and score + explain the base."""
    cutoff = datetime.combine(cfg.live_cutoff, time())
    model, n_snapshots = _fit(tx, cfg.live_cutoff, train_start, step, horizon, seed)
    text, calibration = model.export()
    card = {
        "model": "LightGBM (binary), isotonic calibration on the latest training snapshot",
        "predicts": f"probability of no purchase in the {horizon} days after the cutoff",
        "trained_before": cfg.live_cutoff.isoformat(),
        "training_snapshots": n_snapshots,
        "features": model.features,
        "intended_use": "rank customers for a retention contact by expected lost revenue",
        "not_for": "pricing, credit or any decision about an individual beyond whom to contact",
        **card_extra,
    }
    save_model(model_dir, text, calibration, model.features, card)
    deployed = load_model(model_dir)  # score with the saved files, so what ships is what was tested
    features = build(tx, cutoff)
    recent = tx.filter(
        (pl.col("invoice_ts") < cutoff) & (pl.col("invoice_ts") >= cutoff - timedelta(days=horizon))
    )
    value = recent.group_by("customer_id").agg(
        value_at_risk=pl.col("amount").sum().clip(lower_bound=0.0)
    )
    frame = features.join(value, on="customer_id", how="left").with_columns(
        pl.col("value_at_risk").fill_null(0.0)
    )
    p = deployed.predict(frame)
    _, x = feature_matrix(frame, deployed.features)
    reasons = top_reasons(
        deployed.contributions(frame),
        x,
        deployed.features,
        cfg.reasons_per_customer,
        frame["value_at_risk"].to_numpy().astype(np.float64),
    )
    return (
        frame.select("customer_id", "recency_days", "frequency", "net_revenue", "value_at_risk")
        .with_columns(
            p_churn=pl.Series(p),
            expected_loss=pl.Series(p) * pl.col("value_at_risk"),
            reasons=pl.Series(reasons, dtype=pl.List(pl.String)),
        )
        .sort("expected_loss", descending=True)
    )


def run_decision(
    tx: pl.DataFrame,
    cfg: DecisionConfig,
    train_start: date,
    step: int,
    horizon: int,
    seed: int,
    data_sha256: str,
    model_dir: Path,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Evaluate the policy, then build the live scored list. Returns (results, live scores)."""
    evaluation = evaluate(tx, cfg, train_start, step, horizon, seed)
    prov = provenance(seed, data_sha256)
    live = score_live(
        tx,
        cfg,
        train_start,
        step,
        horizon,
        seed,
        model_dir,
        {
            "evaluation": evaluation["model_metrics"],
            "evaluated_at": evaluation["cutoff"],
            "provenance": prov,
        },
    )
    p = live["p_churn"].to_numpy().astype(np.float64)
    v = live["value_at_risk"].to_numpy().astype(np.float64)
    middle = cfg.save_rates[len(cfg.save_rates) // 2]
    results = {
        "assumptions": {
            "save_rates": list(cfg.save_rates),
            "cost_per_contact": cfg.cost_per_contact,
            "note": "save rate and cost are assumptions; the data has no campaign records",
        },
        "evaluation": evaluation,
        "live": {
            "cutoff": cfg.live_cutoff.isoformat(),
            "customers": live.height,
            "value_at_risk_total": round(float(v.sum()), 2),
            "expected_loss_total": round(float((p * v).sum()), 2),
            "net_value_curve": {
                "save_rate": middle,
                "points": net_value_curve(p, v, middle, cfg.cost_per_contact),
            },
        },
        "provenance": prov,
    }
    return results, live
