# Model card: retention risk

| | |
|---|---|
| Model | LightGBM binary classifier, isotonic calibration on the latest training snapshot |
| Predicts | Probability a customer makes no purchase in the 90 days after the scoring date |
| Trained on | Snapshots every 30 days from 2010-06-01 whose label window ends before the scoring date |
| Features | 14 behavioural features built strictly before the cutoff (recency, frequency, spend, returns, purchase gaps, BG/NBD summaries) plus spend in the last 90 days |
| Files | `artifacts/model/lightgbm.txt` (LightGBM text format), `calibration.json`, `model_card.json` with data checksum, commit and library versions. No pickles, but load only files you produced: LightGBM's text parser is not safe against a crafted model (CVE-2026-92786). |
| Intended use | Ranking customers for a retention contact by expected lost revenue |
| Not for | Pricing, credit, or any decision about a person beyond whom to contact |

## Performance

From the benchmark ([benchmark.md](benchmark.md)), four cutoffs: lost-revenue capture in the top
10% 0.564 ± 0.055, ROC-AUC 0.790 ± 0.017, ECE 0.061 ± 0.032. At the 2011-09-10 evaluation cutoff:
ROC-AUC 0.799, capture 0.655, ECE 0.113.

## Leakage information sheet

Following the model info sheet of Kapoor & Narayanan (2023):

| Question | Answer |
|---|---|
| Is the test set separate from training? | Yes: training rows come only from data before the scoring date, and their labels end on or before it |
| Is preprocessing fitted on test data? | No: calibration uses the latest *training* snapshot |
| Are there duplicates across the split? | Each customer appears once per snapshot; the shuffle test checks for leakage across folds |
| Are any features illegitimate? | The Auditor's label-derivation and single-feature checks pass on every fold |
| Is there temporal leakage? | Point-in-time recomputation and window-overlap checks pass; property tests confirm later rows never change a feature |
| Is the sample representative? | One UK online gift retailer, 2009–2011; not tested on any other business |

## Known weaknesses

Calibration degrades in the Christmas quarter. Top-10% lists change substantially between cutoffs.
No campaign data exists, so the effect of contacting anyone is unknown.
