# 0006 · RetentionBench design choices

**Status:** accepted · November 2026

1. **BG/NBD implemented directly (scipy MLE) instead of PyMC-Marketing.** The closed-form
   likelihood is short; a direct fit is deterministic, runs in under a second and needs no
   compiler toolchain in CI. A test simulates the BG/NBD process and checks the fit recovers the
   parameters. Gamma-Gamma spend modelling is left out: the benchmark ranks by observed value at risk.
2. **Rank by P(lost) × value at risk.** All models share this formula, so capture compares their
   churn signal fairly. A `value_only` reference shows how much comes from value alone.
3. **The recency baseline is learned, not hand-set.** Isotonic regression of the label on recency,
   fitted on training snapshots only. This is the strongest fair version of the original idea.
4. **Temporal calibration split.** LightGBM is fitted on all but the latest training snapshot and
   calibrated on the latest, never on the test period.
5. **DuckDB runs single-threaded.** Parallel float sums changed in the last bits between runs and
   moved LightGBM's results; one thread makes reruns byte-identical and costs ~0.2 s.
6. **"Beats" means a paired bootstrap 95% CI above zero in every fold**, not a higher mean.
7. **Model settings are fixed, not tuned.** Tuning would need a further nested time split; the
   point is a fair comparison of model families, not a leaderboard.
