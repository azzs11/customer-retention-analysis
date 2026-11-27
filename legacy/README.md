# Legacy pipeline (frozen evidence)

Everything in this folder is the original version of the project, kept as it was so the
leakage autopsy (Phase 2, `docs/autopsy.md`) can reproduce and explain its "100% accuracy" claim.
**Do not fix anything here.** The honest pipeline lives in `src/retention/`.

| Path | What it is | Note |
|---|---|---|
| `notebooks/01_data_exploration.ipynb` | Original exploration notebook | Reads `../data/raw/...` |
| `notebooks/02_feature_engineering.ipynb` | RFM, K-means, churn labels | Renamed from `02_feature_engineering..ipynb` (double dot); content unchanged. Reads `data/raw/...`, so it ran from a different directory than notebook 1 |
| `app.py` | Original Streamlit dashboard | Hardcoded 0.423 baseline, pickle load inside a bare `except` |
| `requirements.txt` | Original 2023 pins | plotly pinned twice; does not install on current Python |
| `outputs/figures/feature_importance.png` | Importances of the **first** model (Recency ≈ 0.72) | Source of the README's "72%" claim |
| `outputs/figures/feature_importance_fixed.png` | Importances of the **retrained** model (Monetary ≈ 0.25, Recency ≈ 0.19) | Matches the pickle in commit `3c9d96e`; never reflected in the old README |
| `outputs/models/*.pkl` | Original model and scaler | No longer tracked. Recover with `git show 3c9d96e:outputs/models/churn_model.pkl > churn_model.pkl` (first model: commit `63253aa`) |

The two feature-importance figures are not duplicates: together they show the claim changed
between models without the README being updated, which is part of the autopsy.
