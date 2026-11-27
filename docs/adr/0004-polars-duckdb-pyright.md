# 0004 · polars + DuckDB SQL, pyright strict minus one rule

**Status:** accepted · November 2026

**Decision.** Tables are polars DataFrames (typed API, fast Excel reading via fastexcel, native
pandera support). Features are DuckDB SQL, one file per group, all reading a single `tx_before`
table that is the only place the cutoff filter is applied. pyright runs in strict mode on
`src/` and `tests/` with `reportUnknownMemberType` off, because polars and pandera expose
partially unknown signatures; every other strict rule stays on.

**Consequences.** Adding a feature group means one SQL file and one entry in `FEATURE_GROUPS`;
it cannot see post-cutoff rows unless it bypasses `tx_before`, which review must reject.
