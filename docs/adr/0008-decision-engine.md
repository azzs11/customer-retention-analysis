# 0008 · Decision engine choices

**Status:** accepted · November 2026

1. **Plain-format model files instead of skops.** LightGBM's text format plus a JSON table of
   isotonic breakpoints: data rather than code, diffs cleanly, loads in any LightGBM version that
   reads the format. A test checks the loaded model predicts exactly like the fitted one, and the
   live list is scored from the saved files, so what ships is what was tested.
2. **TreeSHAP from LightGBM itself** (`pred_contrib`), which is exact for trees, instead of adding
   the `shap` package.
3. **Reasons name only what raises risk, then the money at stake.** A list ranked by expected lost
   revenue includes low-risk, high-value customers; inventing a risk for them would mislead.
4. **Two naive baselines, not one.** Top-k by probability alone is a strawman (it calls customers
   who already left). Top-k by probability among customers with recent spend is the fair one.
5. **Save rate and contact cost are config values shown as a grid**, never a single headline number.
