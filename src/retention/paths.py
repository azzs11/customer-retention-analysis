"""Canonical file locations. Data never lives in git."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_ZIP = DATA_DIR / "raw" / "online_retail_ii.zip"
RAW_PARQUET = DATA_DIR / "raw" / "online_retail_ii.parquet"
CLEAN_PARQUET = DATA_DIR / "clean" / "transactions.parquet"
CLEAN_REPORT = DATA_DIR / "clean" / "cleaning_report.json"
FEATURES_DIR = DATA_DIR / "features"
RESULTS_DIR = PROJECT_ROOT / "results"
AUTOPSY_JSON = RESULTS_DIR / "autopsy.json"
BENCH_JSON = RESULTS_DIR / "bench.json"
SEGMENTS_JSON = RESULTS_DIR / "segments.json"
DECISION_JSON = RESULTS_DIR / "decision.json"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "model"
LIVE_SCORES = RESULTS_DIR / "live_scores.parquet"
LEAKAGE_BENCH_JSON = RESULTS_DIR / "leakage_bench_v1.json"
LEAKAGE_BENCH_MD = RESULTS_DIR / "leakage_bench_v1.md"
