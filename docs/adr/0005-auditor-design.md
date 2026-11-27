# 0005 · Leakage Auditor design choices

**Status:** accepted · November 2026

1. **Shuffle labels per customer, not per row.** A row-level shuffle gives each copy of a duplicated
   customer a different random label, so duplicates can never be memorised and the test cannot
   fail. The planted duplicate-rows test caught this. Every row of a customer now shares one
   shuffled label.
2. **Planted leaks are the tests.** Each check has a fixture with a known leak that it must fail on,
   and a clean synthetic shop that it must pass. A check that misses its planted leak is broken.
3. **WARN is not FAIL.** Recency is legitimately strong in retail; the oracle warns at AUC 0.90 and
   fails at 0.98 (`configs/default.toml`).
4. **scikit-learn behind a typed boundary.** sklearn ships without type information;
   `retention/ml.py` is the only module that imports it, so the rest stays pyright-strict.
5. **Legacy point-in-time is SKIP, not PASS.** Its features use all data up to the snapshot, so the
   check has nothing to compare; reporting PASS would overstate it.
