"""One customer: risk, money at stake, and why they are on the list."""

from __future__ import annotations

import html

import polars as pl
import streamlit as st

import ui

scores = ui.live_scores().with_row_index("rank", offset=1)
decision = ui.load("decision")

ui.header(
    "Customer",
    "Why is this customer on the list?",
    "Reasons come from exact TreeSHAP contributions of the model, translated into plain words. Only "
    "what raises risk is listed; if a customer ranks high because of what they spend, it says so.",
)

ids = scores["customer_id"].to_list()
customer = st.selectbox("Customer", ids, index=0, help="Ordered by expected loss, highest first.")
row = scores.filter(pl.col("customer_id") == customer).row(0, named=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.tile("Rank", f"#{row['rank']:,}", f"of {scores.height:,}")
with c2:
    ui.tile(
        "Chance of no purchase",
        f"{row['p_churn']:.0%}",
        f"next 90 days after {decision['live']['cutoff']}",
    )
with c3:
    ui.tile("Spent, last 90 days", ui.money(row["value_at_risk"]))
with c4:
    ui.tile("Expected loss", ui.money(row["expected_loss"]))

st.subheader("Why", anchor=False)
ui.callout(
    "".join(f"<div class='reason'>{html.escape(r)}</div>" for r in row["reasons"]), "blue", "?"
)

st.subheader("What the model sees", anchor=False)
st.dataframe(
    pl.DataFrame(
        {
            "": ["Days since last purchase", "Orders", "Net spend (all time)"],
            "Value": [
                f"{row['recency_days']:,}",
                f"{row['frequency']:,}",
                ui.money(row["net_revenue"]),
            ],
        }
    ),
    hide_index=True,
    width="stretch",
)
