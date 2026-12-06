# 0010 · Leakage benchmark design

**Status:** accepted · December 2026

Tests prove each check catches *a* planted leak. The leakage benchmark measures *how often* the
Auditor catches leaks of each type and strength on the real data, how often it raises a false
alarm, and what each miss costs. `uv run retention leakbench` writes
`results/leakage_bench_v1.{json,md}`.

## Choices

1. **Leaks are planted in the real feature table, not a toy.** Six generators
   (`src/retention/bench/leakage/sql/`), each a seeded SQL transformation in an in-memory DuckDB
   over copies of the clean tables: a label proxy with an innocent name (correlation 0.2–0.9),
   order-count and spend aggregates that read 7–90 days past the cutoff, a label window that starts
   1–30 days before the cutoff, customers duplicated by a join on repeated keys (1–20%), a target
   encoding of the first product fitted on every label (smoothing 100 to 0), and refunds re-dated
   to the original order (25–100%). Tests check that each generator changes what it should
   and nothing else.
2. **The Auditor sees what it would see in practice.** A variant carries its feature table, its
   label, the transactions it believes, its own feature code and the label window it declares.
   `point_in_time` rebuilds with that code from pre-cutoff rows. It cannot see a column joined
   from a static lookup table, or refunds whose timestamps were rewritten. Making the rebuild use
   the honest code instead would make the check look better than it is.
3. **Resample without replacement.** Each replicate audits a random 80% of customers. A bootstrap
   draw with replacement would put duplicate customers into every "clean" table.
4. **Paired, common random numbers.** Replicate *i* of every variant reuses clean resample *i*,
   its folds and its seeds, and all strengths of one leak share their noise. Inflation is a paired
   difference, and detection rises with strength by construction rather than by luck.
5. **Detected means FAIL.** A WARN does not stop a run, so it does not count.
6. **Inflation is what the leaky pipeline would report about itself**: out-of-fold ROC-AUC and
   lost revenue caught in the top 10% under its own label, minus the clean value. A miss
   "matters" when the lower 95% bound of either inflation exceeds 0.01.
7. **Intervals are bootstrap 95% over replicates.** A bootstrap interval collapses at 0% and
   100%, so the report also gives the exact one-sided bound that n/n detections allow.
8. **Report first, then tighten.** The first run used the original six checks. It missed label
   proxies below correlation 0.8, every target encoding, back-dated refunds, and customers
   duplicated at 1–2%. Three checks were then added, to the Auditor and to the benchmark gate,
   and the report keeps detection under both check sets:
   - `duplicate_keys` counts rows per customer. The shuffle test only notices duplicates once
     there are enough copies to memorise.
   - `feature_provenance` fails on any column the registered feature SQL does not produce. A
     moderate proxy or a target encoding looks like a good feature from the table alone; what
     gives it away is that it was joined from outside the feature code.
   - `refund_dating` fails when more than 2% of refund lines carry the exact timestamp of a
     purchase of the same product by the same customer. Honest data: 0.5%.

   No threshold was retuned. Lowering the oracle or too-good ceiling to catch weaker proxies
   would fit this one dataset's strongest honest feature.

## Limits

- **One dataset, one cutoff.** The rates describe this retailer's feature table at 2011-09-10.
  Another dataset will have a different strongest honest feature, so the oracle and
  too-good thresholds will catch proxies at a different strength.
- **Synthetic leak shapes.** Each type is one concrete shape: a Gaussian proxy, one target-encoded
  key, back-dating to the latest matching order. Real leaks are messier, and the rates do not
  carry over to other shapes.
- **`window_overlap` reads declared windows.** It catches every overlap that the pipeline
  declares and none that it hides. The report shows which data checks catch an overlap, if any.
- **`feature_provenance` is a policy, not a detector.** It catches every column from outside
  the feature SQL, honest or not, and none that leak inside it. Point-in-time covers those that
  read future rows; a label proxy written as feature SQL would pass both checks.
- **`refund_dating` catches one signature:** a refund stamped at its order's exact time. A refund
  re-dated to any other earlier time would pass it.
- The target-encoding inflation also includes whatever honest signal the first product carries.
- **One model** (LightGBM) measures inflation, and 20 replicates per cell bound rates only to
  about ±10 percentage points.
