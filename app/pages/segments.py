"""Stable, self-named customer segments, checked against what happened next."""

from __future__ import annotations

import altair as alt
import polars as pl
import streamlit as st

import ui

seg = ui.load("segments")
chosen = next(r for r in seg["selection"] if r["k"] == seg["k"])
original = seg["original_method"]

ui.header(
    f"Segments · {seg['cutoff']}",
    f"{seg['k']} kinds of customer",
    "Built from log-scaled recency, frequency and spend. The number of segments is the best "
    "silhouette among solutions that survive bootstrap refitting and have no tiny outlier clusters. "
    "Names are generated from each segment's statistics.",
)
st.markdown(
    f"Stability {ui.badge('PASS') if seg['stable'] else ui.badge('FAIL')} &nbsp; adjusted Rand "
    f"**{chosen['ari_mean']:.3f}** across bootstrap refits (target 0.7)"
)

frame = pl.DataFrame(seg["segments"]).select(
    pl.col("name"),
    pl.col("customers"),
    pl.col("revenue_share"),
    pl.col("churn_rate_next_90d"),
    pl.col("median_recency_days"),
    pl.col("median_frequency"),
    pl.col("median_net_revenue"),
)
order = frame["name"].to_list()
colors = ui.palette()
st.subheader("Champions are a sixth of customers and most of the revenue", anchor=False)
share = (
    alt.Chart(frame.to_pandas())
    .mark_bar(cornerRadiusEnd=4, height=18, color=colors["accent"])
    .encode(
        x=alt.X("revenue_share:Q", title="Share of revenue", axis=alt.Axis(format="%")),
        y=alt.Y("name:N", sort=order, title=None),
        tooltip=[
            alt.Tooltip("name:N", title="Segment"),
            alt.Tooltip("revenue_share:Q", title="Revenue", format=".1%"),
            alt.Tooltip("customers:Q", title="Customers", format=","),
        ],
    )
)
churn = (
    alt.Chart(frame.to_pandas())
    .mark_bar(cornerRadiusEnd=4, height=18, color=colors["accent"])
    .encode(
        x=alt.X(
            "churn_rate_next_90d:Q",
            title="Bought nothing in the next 90 days",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        y=alt.Y("name:N", sort=order, title=None),
        tooltip=[
            alt.Tooltip("name:N", title="Segment"),
            alt.Tooltip("churn_rate_next_90d:Q", title="Churned", format=".1%"),
        ],
    )
)
left, right = st.columns(2)
with left:
    ui.chart(share.properties(height=200))
with right:
    ui.chart(churn.properties(height=200))

st.dataframe(
    frame,
    hide_index=True,
    width="stretch",
    column_config={
        "name": "Segment",
        "customers": st.column_config.NumberColumn("Customers", format="%,d"),
        "revenue_share": st.column_config.NumberColumn("Revenue share", format="percent"),
        "churn_rate_next_90d": st.column_config.NumberColumn(
            "No purchase, next 90 days", format="percent"
        ),
        "median_recency_days": st.column_config.NumberColumn(
            "Median days since purchase", format="%d"
        ),
        "median_frequency": st.column_config.NumberColumn("Median orders", format="%d"),
        "median_net_revenue": st.column_config.NumberColumn("Median spend", format="£%,d"),
    },
)
ui.callout(
    f"The original clustering (raw spend, k = 4) produced segments of <b>{original['segment_sizes'][0]}</b> "
    f"and <b>{original['segment_sizes'][1]}</b> customers, yet scores ARI {original['ari_mean']:.2f}: "
    "stability alone does not catch outlier clusters. A minimum segment size does.",
    "gray",
    "△",
)
