# Case 001 · Autopsy of a 100%-accurate churn model

**Verdict.** The original model's 100% accuracy came from target leakage and from defining churn in
the same window the features describe. Redone honestly, the same model family scores ROC-AUC
**0.775**, and Recency on its own scores **0.773**. Measured by ROC-AUC the model adds almost
nothing over recency; measured in revenue it does (see [RetentionBench](benchmark.md)).

Every number on this page comes from `results/autopsy.json`; rerun with `uv run retention audit`.

## 1. The claim

The first version of this project reported a Random Forest churn model with 100% accuracy and
Recency as its dominant feature (72% importance), on 4,338 customers with a 33.4% churn rate.

## 2. Reproducing it

The notebooks contain no training code, so the pipeline was rebuilt in
[`src/retention/legacy/pipeline.py`](https://github.com/azzs11/customer-retention-analysis/blob/main/src/retention/legacy/pipeline.py) from three sources:

| Piece | Source |
|---|---|
| Data, cleaning, features, label | `legacy/notebooks/02_feature_engineering.ipynb`, cells 2–7 |
| Feature order and scaling | `legacy/app.py` |
| Model settings | The saved pickle, read without loading it (`pickletools`): scikit-learn 1.7.2 `RandomForestClassifier` defaults, 100 trees, 6 features |
| Train/test split | **Assumption:** 80/20 stratified, seed 42 (no code survives) |

Data: the 2010-12-01 to 2011-12-09 part of Online Retail II, which is the one-year file the notebook used.

| | Original | Rebuilt |
|---|---|---|
| Customers | 4,338 | 4,338 |
| "Churned" | 1,449 (33.4%) | 1,449 (33.4%) |
| Held-out accuracy | 100% | 100% |
| Importance: Recency | 0.72 | 0.719 |
| Importance: AvgDaysBetweenPurchases | ≈0.20 | 0.206 |

The rebuilt importances match `legacy/outputs/figures/feature_importance.png` to two decimals,
which is strong evidence the rebuild is faithful.

## 3. The audit

| Check | Original | Honest | What it means |
|---|---|---|---|
| label_derivation | **FAIL** (Recency, 1.000) | PASS | One threshold on one feature reproduces the label: `Churned = Recency > 90` |
| single_feature_oracle | **FAIL** (Recency, AUC 1.000) | PASS (recency, 0.762) | A single feature solves the task alone |
| point_in_time | SKIP | PASS | No future rows exist after the snapshot; the time problem is in the label |
| window_overlap | **FAIL** | PASS | The label comes from the same window as the features, so nothing is forecast |
| shuffle_test | PASS (0.498) | PASS (0.496) | No row duplication across folds; this was not the problem |
| too_good_to_be_true | **FAIL** (accuracy 1.000) | PASS (AUC 0.775) | The symptom that should have triggered the investigation |

Leakage types follow Kapoor & Narayanan (2023): the first two are *L2, illegitimate features*;
window overlap is *L3.1, temporal leakage*.

## 4. Why it happened

The label was defined as `Recency > 90` and Recency was a model input, so the model only had to
learn one threshold. The forest found it: Recency takes 72% of the importance, and
AvgDaysBetweenPurchases (lifetime ÷ orders, which also grows with time since the last order)
takes most of the rest. Because features and label both describe the same moment, the model
classified customers who had *already* lapsed; it could not say who *will* lapse.

The second figure in the repo, `feature_importance_fixed.png` (Monetary 0.25, Recency 0.19), came
from a retrained model whose pickle replaced the first one. The README kept the old 72% figure.
That model was trained on the same leaky label, so it did not fix the problem either.

## 5. The honest redo

| Setting | Value |
|---|---|
| Cutoff | 2011-09-10 (features use only rows strictly before it) |
| Label | No purchase in the 90 days from the cutoff (window ends 2011-12-09, the last day of data) |
| Data | Cleaned Online Retail II from December 2009 (cancellations as dated lines, ADR 0003) |
| Model | Same Random Forest settings and split |

| Metric | Value |
|---|---|
| Customers | 5,256 |
| Churn rate | 56.5% |
| Held-out accuracy | 71.9% (always predicting "churn": 56.5%) |
| Held-out ROC-AUC | **0.775** |
| Recency alone, ROC-AUC | **0.773** |

The churn rate is higher than the original 33.4% because the question changed: from "has this
customer been away 90 days?" to "will this customer buy in the next 90 days?", which also counts
customers who are recent now but will not return.

## 6. What changes because of this

- The Auditor runs before any benchmark result is written; a failed check stops the run.
- RetentionBench must beat a *tuned recency rule*, not a majority-class baseline. It does, by
  about 15 points of lost-revenue capture ([benchmark](benchmark.md)).
- `src/retention/legacy/` is frozen. `tests/audit/test_legacy_fails.py` asserts it still fails.

## Limits

The train/test split is assumed. The rebuild uses Online Retail II's second year rather than the
original CSV; customer and churn counts match exactly, and the raw line count differs by one row.
