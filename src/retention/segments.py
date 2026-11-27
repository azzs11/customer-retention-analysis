"""Customer segmentation that is stable under resampling and named by its own statistics.

Fixes three problems in the original K-means (ADR 0007): clustering on raw, heavily skewed spend
(which produced a 13-customer outlier cluster), choosing k from an elbow plot alone, and naming
segments by hand (two clusters were both called "Champions").
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np
import polars as pl

from retention.eval.labels import churn_labels
from retention.features.build import build
from retention.ml import FloatArray, IntArray, adjusted_rand, fit_kmeans, silhouette

RFM: tuple[str, ...] = ("recency_days", "frequency", "net_revenue")


@dataclass(frozen=True, slots=True)
class SegmentConfig:
    """Settings from the ``[segments]`` table."""

    cutoff: date
    k_min: int
    k_max: int
    bootstrap: int
    ari_target: float
    silhouette_sample: int
    min_segment_share: float


def rfm_matrix(features: pl.DataFrame, log: bool = True) -> FloatArray:
    """Standardised recency, frequency and spend; log1p first unless ``log`` is False."""
    x = features.select(RFM).cast(pl.Float64).to_numpy().astype(np.float64)
    x = np.clip(x, 0.0, None)
    if log:
        x = np.log1p(x)
    return np.asarray((x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12), dtype=np.float64)


def bootstrap_ari(x: FloatArray, k: int, n_boot: int, seed: int) -> list[float]:
    """Refit on bootstrap resamples; compare each refit's labels on all rows to the full fit."""
    reference = fit_kmeans(x, k, seed).predict(x)
    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for b in range(n_boot):
        idx = rng.integers(0, x.shape[0], x.shape[0])
        refit = fit_kmeans(x[idx], k, seed + b + 1)
        scores.append(adjusted_rand(reference, refit.predict(x)))
    return scores


def choose_k(x: FloatArray, cfg: SegmentConfig, seed: int) -> tuple[int, list[dict[str, Any]]]:
    """Pick the highest-silhouette k among admissible ones.

    Admissible: mean bootstrap ARI meets the target and the smallest segment holds at least
    ``min_segment_share`` of customers.

    Falls back to the most stable k (and the result says it is not stable) if none qualifies.
    """
    table: list[dict[str, Any]] = []
    for k in range(cfg.k_min, cfg.k_max + 1):
        labels = fit_kmeans(x, k, seed).predict(x)
        aris = bootstrap_ari(x, k, cfg.bootstrap, seed)
        table.append(
            {
                "k": k,
                "silhouette": round(silhouette(x, labels, cfg.silhouette_sample, seed), 4),
                "ari_mean": round(float(np.mean(aris)), 4),
                "ari_min": round(float(np.min(aris)), 4),
                "smallest_segment": int(np.bincount(labels).min()),
            }
        )
    floor = cfg.min_segment_share * x.shape[0]
    stable = [
        row
        for row in table
        if row["ari_mean"] >= cfg.ari_target and row["smallest_segment"] >= floor
    ]
    pool = stable or [max(table, key=lambda r: r["ari_mean"])]
    best = max(pool, key=lambda r: r["silhouette"])
    return int(best["k"]), table


def _level(value: float, low: float, high: float, words: tuple[str, str, str]) -> str:
    return words[0] if value <= low else words[2] if value >= high else words[1]


def name_segments(profiles: pl.DataFrame, population: pl.DataFrame) -> list[str]:
    """Name each segment from its median R, F, M relative to population terciles.

    Archetypes come from the R x F grid; spend breaks ties. Names are unique by construction:
    a repeated archetype gets its spend level appended, then a rank if still equal.
    """
    cuts = {
        c: (
            float(population[c].quantile(1 / 3) or 0.0),
            float(population[c].quantile(2 / 3) or 0.0),
        )
        for c in RFM
    }
    archetypes = {
        ("recent", "frequent"): "Champions",
        ("recent", "regular"): "Loyal",
        ("recent", "occasional"): "New or occasional",
        ("lapsing", "frequent"): "At risk, high value",
        ("lapsing", "regular"): "Needs attention",
        ("lapsing", "occasional"): "Drifting",
        ("lapsed", "frequent"): "Can't lose them",
        ("lapsed", "regular"): "Hibernating",
        ("lapsed", "occasional"): "Lost",
    }
    rows = profiles.to_dicts()
    base: list[str] = []
    spend: list[str] = []
    for row in rows:
        r = _level(
            row["median_recency_days"], *cuts["recency_days"], ("recent", "lapsing", "lapsed")
        )
        f = _level(
            row["median_frequency"], *cuts["frequency"], ("occasional", "regular", "frequent")
        )
        m = _level(
            row["median_net_revenue"],
            *cuts["net_revenue"],
            ("low spend", "mid spend", "high spend"),
        )
        base.append(archetypes[(r, f)])
        spend.append(m)
    names = [b if base.count(b) == 1 else f"{b} ({s})" for b, s in zip(base, spend, strict=True)]
    seen: dict[str, int] = {}
    unique: list[str] = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        unique.append(n if names.count(n) == 1 else f"{n} #{seen[n]}")
    return unique


def segment(
    transactions: pl.DataFrame, cfg: SegmentConfig, horizon_days: int, seed: int
) -> dict[str, Any]:
    """Segment the base at the cutoff and report each segment's realised churn afterwards."""
    cutoff = datetime.combine(cfg.cutoff, time())
    features = build(transactions, cutoff)
    x = rfm_matrix(features)
    k, table = choose_k(x, cfg, seed)
    labels: IntArray = fit_kmeans(x, k, seed).predict(x)
    churn = churn_labels(transactions, features["customer_id"], cutoff, horizon_days)
    frame = features.select("customer_id", *RFM).with_columns(
        segment=pl.Series(labels), churned=churn["churned"]
    )
    profiles = (
        frame.group_by("segment")
        .agg(
            customers=pl.len(),
            median_recency_days=pl.col("recency_days").median(),
            median_frequency=pl.col("frequency").median(),
            median_net_revenue=pl.col("net_revenue").median(),
            revenue_share=pl.col("net_revenue").sum(),
            churn_rate_next_90d=pl.col("churned").cast(pl.Float64).mean(),
        )
        .with_columns(revenue_share=pl.col("revenue_share") / pl.col("revenue_share").sum())
        .sort("median_net_revenue", descending=True)
    )
    names = name_segments(profiles, features)
    legacy_x = rfm_matrix(features, log=False)
    legacy_labels = fit_kmeans(legacy_x, 4, seed).predict(legacy_x)
    legacy_aris = bootstrap_ari(legacy_x, 4, cfg.bootstrap, seed)
    chosen = next(r for r in table if r["k"] == k)
    return {
        "cutoff": cfg.cutoff.isoformat(),
        "label_window_end": (cutoff + timedelta(days=horizon_days)).date().isoformat(),
        "customers": features.height,
        "k": k,
        "stable": chosen["ari_mean"] >= cfg.ari_target
        and chosen["smallest_segment"] >= cfg.min_segment_share * features.height,
        "rule": f"max silhouette with mean ARI >= {cfg.ari_target} and every segment >= "
        f"{cfg.min_segment_share:.0%} of customers, k in [{cfg.k_min}, {cfg.k_max}]",
        "selection": table,
        "segments": [
            {
                "name": n,
                **{key: (round(v, 4) if isinstance(v, float) else v) for key, v in row.items()},
            }
            for n, row in zip(names, profiles.to_dicts(), strict=True)
        ],
        "original_method": {
            "description": "K-means, k=4, standardised raw (un-logged) RFM, as originally done",
            "ari_mean": round(float(np.mean(legacy_aris)), 4),
            "ari_min": round(float(np.min(legacy_aris)), 4),
            "segment_sizes": sorted(np.bincount(legacy_labels).tolist()),
        },
    }
