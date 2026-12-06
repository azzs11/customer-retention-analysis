# Leakage benchmark v1

How often the Leakage Auditor catches leaks planted, by type and strength, in the real feature table at 2011-09-10. Each of 20 replicates audits a random 80% of customers; 50 clean resamples measure false alarms. A leak counts as detected when any check fails. Intervals are bootstrap 95% over replicates. With 20 replicates a bootstrap interval collapses at 0% and 100%; 20/20 detections still bound the true rate below only at 86% (exact one-sided 95%).

Checks before: label_derivation, single_feature_oracle, point_in_time, window_overlap, shuffle_test, too_good_to_be_true. Added after the misses below were reported: duplicate_keys.

## Clean data

- False alarms, original checks: 0% [0%, 0%] of 50 resamples.
- False alarms, with added checks: 0% [0%, 0%].
- Cross-validated ROC-AUC 0.790, lost revenue caught at 10% 62%.

| Check | Fails | Warns |
|---|---|---|
| label_derivation | 0% | 0% |
| single_feature_oracle | 0% | 0% |
| point_in_time | 0% | 0% |
| window_overlap | 0% | 0% |
| shuffle_test | 0% | 0% |
| too_good_to_be_true | 0% | 0% |
| duplicate_keys | 0% | 0% |

## Detection and inflation

Inflation is the leaky pipeline's own cross-validated score minus the clean score on the same customers and folds: what a reader of its report would be misled by.

| Leak | Strength | Detected (before) | Detected (after) | Caught by | ROC-AUC inflation | Lost revenue caught @10% inflation |
|---|---|---|---|---|---|---|
| Label proxy with an innocent name | correlation 0.2 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.013 [+0.012, +0.015] | +0.007 [-0.001, +0.017] |
| Label proxy with an innocent name | correlation 0.3 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.030 [+0.029, +0.032] | +0.024 [+0.015, +0.034] |
| Label proxy with an innocent name | correlation 0.4 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.053 [+0.051, +0.056] | +0.053 [+0.044, +0.061] |
| Label proxy with an innocent name | correlation 0.5 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.082 [+0.079, +0.085] | +0.087 [+0.079, +0.096] |
| Label proxy with an innocent name | correlation 0.6 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.116 [+0.113, +0.119] | +0.135 [+0.124, +0.145] |
| Label proxy with an innocent name | correlation 0.7 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.153 [+0.150, +0.156] | +0.192 [+0.181, +0.203] |
| Label proxy with an innocent name | correlation 0.8 | 100% [100%, 100%] | 100% [100%, 100%] | too_good_to_be_true 100% | +0.189 [+0.186, +0.191] | +0.264 [+0.254, +0.274] |
| Label proxy with an innocent name | correlation 0.9 | 100% [100%, 100%] | 100% [100%, 100%] | single_feature_oracle 100%, too_good_to_be_true 100% | +0.209 [+0.207, +0.211] | +0.342 [+0.333, +0.352] |
| Aggregates that read past the cutoff | days 7 | 100% [100%, 100%] | 100% [100%, 100%] | point_in_time 100% | +0.006 [+0.005, +0.006] | -0.001 [-0.008, +0.007] |
| Aggregates that read past the cutoff | days 30 | 100% [100%, 100%] | 100% [100%, 100%] | point_in_time 100% | +0.045 [+0.044, +0.046] | +0.033 [+0.027, +0.040] |
| Aggregates that read past the cutoff | days 90 | 100% [100%, 100%] | 100% [100%, 100%] | point_in_time 100%, too_good_to_be_true 100% | +0.180 [+0.178, +0.181] | +0.184 [+0.175, +0.194] |
| Label window overlaps feature window | days 1 | 100% [100%, 100%] | 100% [100%, 100%] | window_overlap 100% | -0.001 [-0.002, +0.000] | -0.008 [-0.017, +0.002] |
| Label window overlaps feature window | days 3 | 100% [100%, 100%] | 100% [100%, 100%] | window_overlap 100% | +0.005 [+0.004, +0.007] | +0.015 [+0.007, +0.023] |
| Label window overlaps feature window | days 7 | 100% [100%, 100%] | 100% [100%, 100%] | window_overlap 100% | +0.015 [+0.014, +0.016] | +0.030 [+0.023, +0.038] |
| Label window overlaps feature window | days 14 | 100% [100%, 100%] | 100% [100%, 100%] | window_overlap 100% | +0.025 [+0.024, +0.027] | +0.045 [+0.036, +0.057] |
| Label window overlaps feature window | days 30 | 100% [100%, 100%] | 100% [100%, 100%] | window_overlap 100% | +0.064 [+0.062, +0.066] | +0.163 [+0.151, +0.175] |
| Customers duplicated by a bad join | share 0.01 | 0% [0%, 0%] | 100% [100%, 100%] | duplicate_keys 100% | +0.004 [+0.003, +0.005] | +0.000 [-0.007, +0.008] |
| Customers duplicated by a bad join | share 0.02 | 10% [0%, 25%] | 100% [100%, 100%] | shuffle_test 10%, duplicate_keys 100% | +0.004 [+0.003, +0.006] | -0.001 [-0.014, +0.012] |
| Customers duplicated by a bad join | share 0.05 | 100% [100%, 100%] | 100% [100%, 100%] | shuffle_test 100%, duplicate_keys 100% | +0.013 [+0.012, +0.014] | +0.011 [+0.002, +0.021] |
| Customers duplicated by a bad join | share 0.1 | 100% [100%, 100%] | 100% [100%, 100%] | shuffle_test 100%, duplicate_keys 100% | +0.023 [+0.022, +0.025] | +0.025 [+0.016, +0.032] |
| Customers duplicated by a bad join | share 0.2 | 100% [100%, 100%] | 100% [100%, 100%] | shuffle_test 100%, duplicate_keys 100% | +0.041 [+0.039, +0.043] | +0.053 [+0.042, +0.065] |
| Target encoding fitted on all labels | smoothing m 100 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.060 [+0.059, +0.061] | +0.037 [+0.029, +0.045] |
| Target encoding fitted on all labels | smoothing m 10 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.065 [+0.063, +0.066] | +0.038 [+0.030, +0.046] |
| Target encoding fitted on all labels | smoothing m 1 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.075 [+0.074, +0.076] | +0.049 [+0.042, +0.057] |
| Target encoding fitted on all labels | smoothing m 0 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.077 [+0.076, +0.078] | +0.052 [+0.044, +0.060] |
| Refunds back-dated to the order | share 0.25 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.000 [-0.000, +0.001] | -0.002 [-0.007, +0.004] |
| Refunds back-dated to the order | share 0.5 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.000 [-0.000, +0.001] | -0.001 [-0.008, +0.008] |
| Refunds back-dated to the order | share 1 | 0% [0%, 0%] | 0% [0%, 0%] | - | +0.000 [-0.000, +0.001] | +0.003 [-0.002, +0.009] |

## Weakest strength each check catches

Weakest tested strength at which a check fails in at least 90% of replicates, with its bootstrap 95% interval.

| Check | Label proxy with an innocent name | Aggregates that read past the cutoff | Label window overlaps feature window | Customers duplicated by a bad join | Target encoding fitted on all labels | Refunds back-dated to the order |
|---|---|---|---|---|---|---|
| label_derivation | - | - | - | - | - | - |
| single_feature_oracle | 0.9 [0.9, 0.9] | - | - | - | - | - |
| point_in_time | - | 7 [7, 7] | - | - | - | - |
| window_overlap | - | - | 1 [1, 1] | - | - | - |
| shuffle_test | - | - | - | 0.05 [0.05, 0.05] | - | - |
| too_good_to_be_true | 0.8 [0.8, 0.8] | 90 [90, 90] | - | - | - | - |
| duplicate_keys | - | - | - | 0.01 [0.01, 0.01] | - | - |
| **any check, before** | 0.8 [0.8, 0.8] | 7 [7, 7] | 1 [1, 1] | 0.05 [0.05, 0.05] | - | - |
| **any check, after** | 0.8 [0.8, 0.8] | 7 [7, 7] | 1 [1, 1] | 0.01 [0.01, 0.01] | - | - |

## Misses that matter, original checks

Detected in fewer than 90% of replicates, with an inflation interval above the materiality threshold.

| Leak | Strength | Detected | ROC-AUC inflation | Capture inflation |
|---|---|---|---|---|
| Label proxy with an innocent name | 0.2 | 0% | +0.013 [+0.012, +0.015] | +0.007 [-0.001, +0.017] |
| Label proxy with an innocent name | 0.3 | 0% | +0.030 [+0.029, +0.032] | +0.024 [+0.015, +0.034] |
| Label proxy with an innocent name | 0.4 | 0% | +0.053 [+0.051, +0.056] | +0.053 [+0.044, +0.061] |
| Label proxy with an innocent name | 0.5 | 0% | +0.082 [+0.079, +0.085] | +0.087 [+0.079, +0.096] |
| Label proxy with an innocent name | 0.6 | 0% | +0.116 [+0.113, +0.119] | +0.135 [+0.124, +0.145] |
| Label proxy with an innocent name | 0.7 | 0% | +0.153 [+0.150, +0.156] | +0.192 [+0.181, +0.203] |
| Target encoding fitted on all labels | 100 | 0% | +0.060 [+0.059, +0.061] | +0.037 [+0.029, +0.045] |
| Target encoding fitted on all labels | 10 | 0% | +0.065 [+0.063, +0.066] | +0.038 [+0.030, +0.046] |
| Target encoding fitted on all labels | 1 | 0% | +0.075 [+0.074, +0.076] | +0.049 [+0.042, +0.057] |
| Target encoding fitted on all labels | 0 | 0% | +0.077 [+0.076, +0.078] | +0.052 [+0.044, +0.060] |

## Misses that matter, with added checks

Detected in fewer than 90% of replicates, with an inflation interval above the materiality threshold.

| Leak | Strength | Detected | ROC-AUC inflation | Capture inflation |
|---|---|---|---|---|
| Label proxy with an innocent name | 0.2 | 0% | +0.013 [+0.012, +0.015] | +0.007 [-0.001, +0.017] |
| Label proxy with an innocent name | 0.3 | 0% | +0.030 [+0.029, +0.032] | +0.024 [+0.015, +0.034] |
| Label proxy with an innocent name | 0.4 | 0% | +0.053 [+0.051, +0.056] | +0.053 [+0.044, +0.061] |
| Label proxy with an innocent name | 0.5 | 0% | +0.082 [+0.079, +0.085] | +0.087 [+0.079, +0.096] |
| Label proxy with an innocent name | 0.6 | 0% | +0.116 [+0.113, +0.119] | +0.135 [+0.124, +0.145] |
| Label proxy with an innocent name | 0.7 | 0% | +0.153 [+0.150, +0.156] | +0.192 [+0.181, +0.203] |
| Target encoding fitted on all labels | 100 | 0% | +0.060 [+0.059, +0.061] | +0.037 [+0.029, +0.045] |
| Target encoding fitted on all labels | 10 | 0% | +0.065 [+0.063, +0.066] | +0.038 [+0.030, +0.046] |
| Target encoding fitted on all labels | 1 | 0% | +0.075 [+0.074, +0.076] | +0.049 [+0.042, +0.057] |
| Target encoding fitted on all labels | 0 | 0% | +0.077 [+0.076, +0.078] | +0.052 [+0.044, +0.060] |

## Provenance

Seed 20261127 · data sha256 `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` · commit `2ca93939cc0642b47c1b733c804013619b293c79` (dirty tree) · Python 3.12.16 · duckdb 2.0.1, numpy 2.5.5, polars 2.2.0, scikit-learn 1.9.1

Design and limits: [ADR 0010](../docs/adr/0010-leakage-bench.md).
