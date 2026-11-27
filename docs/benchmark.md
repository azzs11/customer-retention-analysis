# RetentionBench

**Verdict.** BG/NBD, LightGBM and a Weibull survival model all beat the tuned recency rule at
catching lost revenue: contacting the top 10% of customers they flag captures **55–56%** of the
revenue that is actually lost, against **41%** for the recency rule. The paired bootstrap 95%
interval of each model's gain is above zero in every one of the four folds. The recency rule is
no better than ranking customers by recent spend alone (40%). **A 4-parameter BG/NBD model that
never sees a label matches gradient boosting.** No model meets the calibration target (ECE ≤ 0.05)
on average, and the contact lists change a lot from one cutoff to the next.

Every number below is from `results/bench.json`; rerun with `uv run retention bench` (about 10 s).

## Protocol

| Item | Definition |
|---|---|
| Test cutoffs | 2011-03-01, 2011-05-01, 2011-07-01, 2011-09-10 (expanding window) |
| Features | Built from transactions strictly before the cutoff (`src/retention/features/sql/`) |
| Label (*lost*) | No purchase in the 90 days from the cutoff |
| Value at risk | Net spend in the 90 days before the cutoff |
| Lost value | Value at risk if lost, else 0 |
| Ranking | P(lost) × value at risk, i.e. expected lost revenue |
| Training data | Snapshots every 30 days from 2010-06-01 whose 90-day label window ends on or before the test cutoff, built only from rows before it |
| Audit gate | label-derivation, single-feature oracle, point-in-time and window-overlap checks run on every fold; any FAIL stops the run |
| Too-good gate | Any model above ROC-AUC 0.95 stops the run |
| Uncertainty | Paired bootstrap (500 resamples of customers) of each model's capture@10 gain over the recency rule |

## Models

| Model | What it is | Uses labels? |
|---|---|---|
| value_only | *Reference, not a model:* one churn rate for all, so the list is ranked by value | rate only |
| recency_rule | Isotonic map from recency to churn probability, fitted on training snapshots | yes |
| bg_nbd | BG/NBD (Fader, Hardie & Lee 2005), maximum likelihood on pre-cutoff histories; P(no purchase in 90 days) | no |
| lightgbm | Gradient boosting on all features; isotonic calibration on the latest training snapshot | yes |
| weibull_aft | Weibull accelerated failure time model of days to next purchase; P(no purchase in 90 days) = S(90) | yes (durations) |

## Results (mean ± s.d. over 4 folds)

| Model | capture@10 | capture@20 | ROC-AUC | PR-AUC | Brier | ECE | Top-10% overlap between cutoffs |
|---|---|---|---|---|---|---|---|
| value_only | 0.397 ± 0.030 | 0.687 ± 0.035 | 0.500 | 0.630 | 0.240 | 0.083 | 0.42–0.47 |
| recency_rule | 0.409 ± 0.025 | 0.684 ± 0.033 | 0.758 ± 0.018 | 0.825 | 0.193 | 0.066 | 0.38–0.40 |
| bg_nbd | 0.559 ± 0.048 | 0.798 ± 0.026 | **0.804** ± 0.013 | **0.854** | **0.173** | 0.072 | 0.25–0.29 |
| lightgbm | **0.564** ± 0.055 | **0.799** ± 0.050 | 0.790 ± 0.017 | 0.836 | 0.176 | **0.061** | 0.20–0.23 |
| weibull_aft | 0.549 ± 0.045 | 0.783 ± 0.028 | 0.794 ± 0.010 | 0.848 | 0.180 | 0.083 | 0.20–0.24 |

### Gain over the recency rule in capture@10, 95% CI per fold

| Fold | bg_nbd | lightgbm | weibull_aft | value_only |
|---|---|---|---|---|
| 2011-03-01 | [0.113, 0.204] | [0.103, 0.204] | [0.071, 0.214] | [−0.006, 0.036] |
| 2011-05-01 | [0.087, 0.165] | [0.082, 0.164] | [0.084, 0.159] | [−0.053, −0.010] |
| 2011-07-01 | [0.091, 0.170] | [0.095, 0.196] | [0.081, 0.167] | [−0.038, 0.013] |
| 2011-09-10 | [0.133, 0.222] | [0.153, 0.249] | [0.132, 0.215] | [−0.049, 0.007] |

## Reading the results

- **Recency alone does not find lost revenue.** Recent spenders are, by construction, recent, so
  the rule rates them safe; ranking by risk × value then mostly ranks by value. The models that
  also know purchase *rhythm* (frequency, gaps) find valuable customers who are overdue.
- **BG/NBD ≈ LightGBM.** The probabilistic model needs no labels, no training snapshots and four
  parameters, and has the best ROC-AUC, PR-AUC and Brier score. Gradient boosting's edge on
  capture is inside the noise. For a small retailer this is the practical recommendation.
- **Calibration is not good enough yet.** Mean ECE is 0.061–0.083 against a target of 0.05. The
  last fold (Sep–Dec, the Christmas season) is the worst for the label-trained models: churn is
  lower than any training period they saw. Seasonal features or recalibration are P5 work.
- **Lists are unstable.** Only 20–29% of a model's top-10% list carries over to the next cutoff
  two months later. A campaign should be rebuilt each cycle, not reused.
- **This is what the autopsy predicted, and the opposite of what it showed.** In Case 001 a Random
  Forest barely beat recency on ROC-AUC (0.775 vs 0.773). Measured in money, the gap is large.

## Limits

One retailer, two years, four folds. Value at risk is past spend, not a forecast of future spend;
the dataset has no campaign data, so whether a contact would *save* anyone is not measured (see
the save-rate grid in P5). Model settings are fixed, not tuned, to keep the comparison simple.
