# Customer Retention Analysis

> **Status: being rebuilt (v2, in progress).** The earlier version of this project reported
> results that its code cannot reproduce. Those claims have been withdrawn; see
> [What changed](#what-changed). Numbers will return to this page only when they come from a
> reproducible run.

A customer-retention study on the UCI Online Retail II dataset that audits itself for data
leakage, validates honestly over time, and ranks customers by the revenue a retention contact can
still save rather than by an accuracy score.

## What changed

The first version claimed 100% churn-prediction accuracy, a 72% feature importance for Recency,
and £250k+ of savable revenue. On review:

- churn was defined as *Recency > 90 days* while Recency was also a model input, so the label
  could be read straight off a feature (target leakage);
- features and labels came from the same time window, so the model classified the present instead
  of forecasting the future;
- no training code for the model existed in the repository, and the saved model's own feature
  importances did not match the 72% figure;
- nothing in the code computed the £250k figure.

The original notebooks, app and figures are preserved unchanged in [`legacy/`](legacy/).

**[Case 001: the autopsy](docs/autopsy.md).** Rebuilt faithfully, the original pipeline reproduces
100% accuracy and fails 4 of 6 leakage checks. Redone with features before a cutoff and a label
from the 90 days after it, the same model scores ROC-AUC 0.775, against 0.773 for Recency alone
(`results/autopsy.json`, `uv run retention audit`).

**[RetentionBench](docs/benchmark.md).** Across four rolling cutoffs, contacting the top 10% of
customers flagged by BG/NBD, LightGBM or a survival model captures 55–56% of the revenue that is
lost, against 41% for a tuned recency rule (95% CI of the gain above zero in every fold). A
4-parameter BG/NBD model that never sees a label matches gradient boosting
(`results/bench.json`, `uv run retention bench`).

## Roadmap

| Phase | Scope |
|---|---|
| P0 | Reproducible project foundation, tooling and CI ✓ |
| P1 | Data fetch, schema validation, cancellation handling, point-in-time features ✓ |
| P2 | Leakage Auditor and autopsy of the original pipeline ✓ |
| P3 | RetentionBench: four model families on four rolling cutoffs, money-based metrics ✓ |
| P4 | Stable customer segmentation ← *next* |
| P5 | Budget-aware decision engine with explanations |
| P6 | Dashboard redesign and deployment |
| P7 | Documentation site, write-up and v1.0 release |

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync            # install locked dependencies (Python 3.12)
make check         # ruff, pyright (strict), pytest with coverage gate
make hooks         # install pre-commit hooks
uv run retention --help
```

## Data

UCI Online Retail II (Chen, 2012), licensed CC BY 4.0. Data files are never committed:

```bash
uv run retention fetch      # download and verify the checksum
uv run retention clean      # cleaned transactions + cleaning report
uv run retention features --cutoff 2011-06-01
```

Every feature is computed from transactions strictly before the cutoff; property tests check
that adding later rows never changes a value. Sources, licence and cleaning rules: [DATA.md](DATA.md).
