# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## 1.0.0

- **Data**: checksum-verified download, schema validation, and cleaning that accounts for every
  row it drops. Refunds are kept as their own dated lines.
- **Leakage Auditor**: nine checks, seven of them run on every benchmark fold. A failed check
  stops the run.
- **Leakage benchmark**: six kinds of leak planted at 28 strengths, to measure what the Auditor
  catches.
- **RetentionBench**: a recency rule, BG/NBD, LightGBM and a Weibull survival model at four rolling
  cutoffs, scored by the lost revenue they catch.
- **Contact policy**: whom to call by expected net value, with reasons in plain words.
- **Segments**: *k* chosen by stability under resampling; names generated from the data.
- **Case file**: a Streamlit app that reads only the published results.
- `retention compare` checks a rerun against the published results.
