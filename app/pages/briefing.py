"""Whom to call this cycle, what it is worth, and why each customer is on the list."""

from __future__ import annotations

import altair as alt
import numpy as np
import polars as pl
import streamlit as st

import ui
from retention.decide.budget import expected_net_value, plan_contacts

decision = ui.load("decision")
scores = ui.live_scores()
save_rate = float(st.session_state.get("save_rate", 0.15))
cost = float(st.session_state.get("cost", decision["assumptions"]["cost_per_contact"]))
live = decision["live"]

ui.header(
    f"Briefing · scored {live['cutoff']}",
    "Whom to call",
    "Customers ranked by the revenue a call can still save: chance they stop buying, times what "
    "they spent in the last 90 days, minus the cost of calling. The list stops where calls stop "
    "paying for themselves.",
)

if not ui.audit_passed():
    ui.callout(
        "<b>The leakage audit failed.</b> Numbers from a pipeline that fails its own checks are not "
        "shown. Open <b>Case 001</b> for the failing check. "
        + ui.help_link("the-audit-stops-the-run"),
        "red",
        "⛔",
    )
    st.stop()

p = scores["p_churn"].to_numpy().astype(np.float64)
v = scores["value_at_risk"].to_numpy().astype(np.float64)
n = scores.height
cap = st.slider("Most customers we can call", 50, n, min(1000, n), step=50)
chosen = plan_contacts(p, v, save_rate, cost, cap)
gain = expected_net_value(p, v, save_rate, cost)
expected = float(gain[chosen].sum())
loss_total = float((p * v).sum())
loss_covered = float((p * v)[chosen].sum())

ui.callout(
    f"Call <b>{chosen.size:,}</b> customers. Expected net value <b>{ui.money(expected)}</b> at a "
    f"<b>{save_rate:.0%}</b> save rate and <b>£{cost:,.0f}</b> per call "
    "<span style='opacity:.7'>(both assumptions, set in the sidebar)</span>.",
    "blue",
    "☎",
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.tile("Customers to call", f"{chosen.size:,}", f"of {n:,} scored")
with c2:
    ui.tile("Expected net value", ui.money(expected), "assumption-driven")
with c3:
    ui.tile(
        "Expected loss on the list",
        ui.money(loss_covered),
        f"{loss_covered / loss_total:.0%} of all expected loss",
    )
with c4:
    ui.tile("Spend in last 90 days", ui.money(float(v.sum())), "across every scored customer")

st.subheader("Each extra call is worth less than the last", anchor=False)
order = np.sort(gain)[::-1]
cumulative = np.cumsum(order)
step = max(1, n // 200)
curve = pl.DataFrame({"calls": np.arange(1, n + 1)[::step], "net": cumulative[::step]})
colors = ui.palette()
line = (
    alt.Chart(curve.to_pandas())
    .mark_line(strokeWidth=2, color=colors["accent"])
    .encode(
        x=alt.X("calls:Q", title="Customers called, best first"),
        y=alt.Y("net:Q", title="Expected net value (£)"),
        tooltip=[
            alt.Tooltip("calls:Q", title="Calls", format=","),
            alt.Tooltip("net:Q", title="Net £", format=",.0f"),
        ],
    )
)
rule = (
    alt.Chart(pl.DataFrame({"calls": [int(chosen.size)]}).to_pandas())
    .mark_rule(strokeDash=[4, 3], color=colors["muted"])
    .encode(x="calls:Q")
)
ui.chart(line + rule)
st.caption(
    "The dashed line is your list. Past the peak, each call costs more than it is expected to save."
)

st.subheader("The list", anchor=False)
table = (
    scores[chosen.tolist()]
    .with_row_index("rank", offset=1)
    .with_columns(pl.col("reasons").list.join(" · ").alias("why"))
    .select(
        "rank",
        pl.col("customer_id").alias("customer"),
        (pl.col("p_churn") * 100).round(0).alias("risk_pct"),
        pl.col("value_at_risk").round(0).alias("spent_90d"),
        pl.col("expected_loss").round(0),
        "why",
    )
)
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    height=420,
    column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "customer": st.column_config.NumberColumn("Customer", format="%d"),
        "risk_pct": st.column_config.ProgressColumn(
            "Risk", min_value=0, max_value=100, format="%d%%"
        ),
        "spent_90d": st.column_config.NumberColumn("Spent, last 90 days", format="£%,d"),
        "expected_loss": st.column_config.NumberColumn("Expected loss", format="£%,d"),
        "why": st.column_config.TextColumn("Why", width="large"),
    },
)
st.download_button(
    "Download the list (CSV)",
    table.write_csv().encode("utf-8"),
    file_name=f"call_list_{live['cutoff']}.csv",
    mime="text/csv",
    icon=":material/download:",
)
