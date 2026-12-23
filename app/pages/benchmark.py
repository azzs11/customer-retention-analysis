"""Four model families against a tuned recency rule, measured in lost revenue caught."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

import ui

bench = ui.load("bench")
summary = bench["summary"]
models = ["value_only", "recency_rule", "bg_nbd", "lightgbm", "weibull_aft"]
labels = {
    "value_only": "Recent spend only",
    "recency_rule": "Recency rule (tuned)",
    "bg_nbd": "BG/NBD",
    "lightgbm": "LightGBM",
    "weibull_aft": "Weibull survival",
}

ui.header(
    f"Benchmark · {len(bench['folds'])} rolling cutoffs",
    "Who finds the revenue that leaves",
    "Every model trains only on data before each cutoff and is scored on what customers did in the "
    "90 days after it. The question: call the top 10% a model flags; how much of the revenue that is "
    "actually lost is in that list?",
)
verdict = summary["verdict"]
winners = [labels[m] for m, v in verdict["models"].items() if v["beats_baseline"]]
ui.callout(
    (
        f"<b>{', '.join(winners)}</b> each beat the tuned recency rule at every cutoff; the 95% "
        "interval of the gain is above zero every time."
    )
    if winners
    else "No model beats the tuned recency rule at every cutoff with a 95% interval above zero.",
    "green" if winners else "gray",
    "✓" if winners else "△",
)

rows = [
    {
        "model": labels[m],
        "capture": summary[m]["capture@10"]["mean"],
        "lo": summary[m]["capture@10"]["mean"] - summary[m]["capture@10"]["std"],
        "hi": summary[m]["capture@10"]["mean"] + summary[m]["capture@10"]["std"],
        "baseline": m in ("value_only", "recency_rule"),
    }
    for m in models
]
frame = pl.DataFrame(rows).to_pandas()
colors = ui.palette()
order = [labels[m] for m in models]
bar = (
    alt.Chart(frame)
    .mark_bar(cornerRadiusEnd=4, height=18)
    .encode(
        x=alt.X(
            "capture:Q",
            title="Lost revenue caught by calling the top 10% (mean of folds)",
            axis=alt.Axis(format="%"),
        ),
        y=alt.Y("model:N", sort=order, title=None),
        color=alt.condition(
            alt.datum.baseline, alt.value(colors["muted"]), alt.value(colors["accent"])
        ),
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("capture:Q", title="Caught", format=".1%"),
        ],
    )
)
spread = (
    alt.Chart(frame)
    .mark_rule(strokeWidth=2, color=colors["ink"])
    .encode(x="lo:Q", x2="hi:Q", y=alt.Y("model:N", sort=order))
)
st.subheader("Models that know purchase rhythm catch about 15 points more", anchor=False)
ui.chart((bar + spread).properties(height=230))
st.caption("Grey bars are baselines. Whiskers show ±1 s.d. across the four cutoffs.")

st.subheader("The gap holds at every cutoff", anchor=False)
fold_rows = [
    {"cutoff": f["cutoff"], "model": labels[m], "capture": f["scores"][m]["capture@10"]}
    for f in bench["folds"]
    for m in models
]
series = colors["series"].split(",")
lines = (
    alt.Chart(pl.DataFrame(fold_rows).to_pandas())
    .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True))
    .encode(
        x=alt.X("cutoff:O", title="Cutoff", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(
            "capture:Q",
            title="Lost revenue caught (top 10%)",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(zero=False),
        ),
        color=alt.Color(
            "model:N",
            sort=order,
            scale=alt.Scale(domain=order, range=series),
            legend=alt.Legend(title=None, orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("cutoff:O"),
            alt.Tooltip("model:N"),
            alt.Tooltip("capture:Q", format=".1%"),
        ],
    )
    .properties(height=300)
)
ui.chart(lines)

with st.expander("All metrics, as a table"):
    table = pl.DataFrame(
        [
            {
                "Model": labels[m],
                "Caught @10%": summary[m]["capture@10"]["mean"],
                "Caught @20%": summary[m]["capture@20"]["mean"],
                "ROC-AUC": summary[m]["roc_auc"]["mean"],
                "PR-AUC": summary[m]["pr_auc"]["mean"],
                "Brier": summary[m]["brier"]["mean"],
                "Calibration error": summary[m]["ece"]["mean"],
                "Top-10% kept next cutoff": sum(summary[m]["top_list_kept"])
                / len(summary[m]["top_list_kept"]),
            }
            for m in models
        ]
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in table.columns[1:]},
    )

contenders = list(bench["summary"]["verdict"]["models"])
errors = [summary[m]["ece"]["mean"] for m in contenders]
kept = [share for m in contenders for share in summary[m]["top_list_kept"]]
ui.callout(
    f"<b>Not solved:</b> calibration error averages {min(errors):.3f}–{max(errors):.3f} against a 0.05 "
    f"target, and only {min(kept):.0%}–{max(kept):.0%} of a model's top-10% list is still on it at the "
    "next cutoff. Rebuild the list every cycle.",
    "gray",
    "△",
)
