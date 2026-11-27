"""Case 001: why the original churn model scored 100%, exhibit by exhibit."""

from __future__ import annotations

from typing import Any

import altair as alt
import polars as pl
import streamlit as st

import ui

autopsy = ui.load("autopsy")
legacy, honest = autopsy["legacy"], autopsy["honest"]
audits: dict[str, dict[str, dict[str, Any]]] = {
    side: {r["check"]: r for r in autopsy["audit"][side]["results"]}
    for side in ("legacy", "honest")
}

ui.header(
    "Case 001 · closed",
    "The model that was 100% accurate",
    "In January 2026 this project reported a churn model with perfect accuracy. The original "
    "pipeline was rebuilt from what survived and put through six leakage checks. Pick an exhibit.",
)


def statuses(check: str) -> str:
    """Return status pills for one check, original vs honest."""
    return f"Original {ui.badge(audits['legacy'][check]['status'])} &nbsp; Honest redo {ui.badge(audits['honest'][check]['status'])}"


def bars(values: dict[str, float], threshold: float, x_title: str, highlight: str) -> None:
    """Horizontal bars per feature with a dashed threshold; the culprit in the accent colour."""
    frame = pl.DataFrame({"feature": list(values), "score": list(values.values())}).sort(
        "score", descending=True
    )
    colors = ui.palette()
    base = alt.Chart(frame.to_pandas())
    chart = base.mark_bar(cornerRadiusEnd=4, height=14).encode(
        x=alt.X("score:Q", title=x_title, scale=alt.Scale(domain=[0.5, 1.0], clamp=True)),
        y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.condition(
            alt.datum.feature == highlight, alt.value(colors["accent"]), alt.value(colors["muted"])
        ),
        tooltip=[
            alt.Tooltip("feature:N", title="Feature"),
            alt.Tooltip("score:Q", title=x_title, format=".3f"),
        ],
    )
    rule = (
        alt.Chart(pl.DataFrame({"t": [threshold]}).to_pandas())
        .mark_rule(strokeDash=[4, 3])
        .encode(x="t:Q")
    )
    ui.chart((chart + rule).properties(height=36 * len(values)))


EXHIBITS = {
    "A": "The claim reproduces",
    "B": "One threshold reproduces the label",
    "C": "One feature solves it alone",
    "D": "The label describes the past",
    "E": "Not a duplication problem",
    "F": "The tell: an implausible score",
}

index, evidence = st.columns([1, 2.6], gap="large")
with index:
    st.caption("EXHIBITS")
    pick = st.radio(
        "Exhibit",
        list(EXHIBITS),
        format_func=lambda k: f"{k} · {EXHIBITS[k]}",
        label_visibility="collapsed",
    )

with evidence:
    st.subheader(f"Exhibit {pick} · {EXHIBITS[pick]}", anchor=False)
    if pick == "A":
        imp = legacy["feature_importances"]
        st.markdown(
            f"Rebuilt from the notebook, the app's feature order and the saved model's settings, the "
            f"original pipeline gives **{legacy['customers']:,}** customers, **{legacy['churned']:,}** "
            f"churned and held-out accuracy **{legacy['accuracy']:.0%}**, exactly as claimed."
        )
        st.dataframe(
            pl.DataFrame(
                {
                    "": ["Recency importance", "AvgDaysBetweenPurchases importance", "Accuracy"],
                    "Original repo": ["0.72", "0.20", "100%"],
                    "Rebuilt": [
                        f"{imp['Recency']:.3f}",
                        f"{imp['AvgDaysBetweenPurchases']:.3f}",
                        f"{legacy['accuracy']:.0%}",
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("The rebuilt importances match the original chart to two decimals.")
    elif pick == "B":
        st.markdown(statuses("label_derivation"))
        ev = audits["legacy"]["label_derivation"]["evidence"]
        bars(
            ev["stump_balanced_accuracy"],
            ev["threshold"],
            "Best single-threshold balanced accuracy",
            "Recency",
        )
        st.markdown(
            "The label was `Churned = Recency > 90`. A single cut on Recency recovers it perfectly."
        )
    elif pick == "C":
        st.markdown(statuses("single_feature_oracle"))
        left, right = st.columns(2)
        with left:
            st.caption("ORIGINAL")
            bars(
                audits["legacy"]["single_feature_oracle"]["evidence"]["auc"],
                0.98,
                "ROC-AUC alone",
                "Recency",
            )
        with right:
            st.caption("HONEST REDO")
            honest_auc = audits["honest"]["single_feature_oracle"]["evidence"]["auc"]
            top = dict(sorted(honest_auc.items(), key=lambda kv: -kv[1])[:6])
            bars(top, 0.98, "ROC-AUC alone", "recency_days")
    elif pick == "D":
        st.markdown(statuses("window_overlap"))
        lw = audits["honest"]["window_overlap"]["evidence"]["label_window"]
        st.markdown(
            f"**Original:** features and label both computed on **{legacy['snapshot'][:10]}**, the day after "
            "the data ends. The model classified customers who had *already* stopped buying.\n\n"
            f"**Honest redo:** features use data before **{lw[0][:10]}**; the label asks whether the customer "
            f"buys anything between **{lw[0][:10]}** and **{lw[1][:10]}**. Nothing the model sees overlaps "
            "with what it predicts."
        )
    elif pick == "E":
        st.markdown(statuses("shuffle_test"))
        a = audits["legacy"]["shuffle_test"]["evidence"]["auc_on_shuffled_labels"]
        b = audits["honest"]["shuffle_test"]["evidence"]["auc_on_shuffled_labels"]
        st.markdown(
            f"With labels shuffled across customers, a model should score about 0.5. It does: **{a:.3f}** "
            f"(original) and **{b:.3f}** (honest). The leak was not duplicated customers; it was the label itself."
        )
    else:
        st.markdown(statuses("too_good_to_be_true"))
        st.markdown(
            f"Accuracy of **{legacy['accuracy']:.0%}** on a behavioural forecasting task should have been the "
            f"first warning. Redone honestly, the same model family scores ROC-AUC **{honest['roc_auc']:.3f}**, "
            f"and Recency alone scores **{honest['recency_only_roc_auc']:.3f}**."
        )

ui.verdict(
    "The 100% came from defining churn as <i>Recency &gt; 90 days</i> and feeding Recency to the model, "
    "on the same day the label was measured. Nothing was predicted. Redone with features before a cutoff "
    f"and a label from the 90 days after it, the model scores ROC-AUC {honest['roc_auc']:.3f}."
)
