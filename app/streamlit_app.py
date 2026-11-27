"""Retention case file: the audit of a 100%-accurate churn model, and whom to call instead."""

from __future__ import annotations

import streamlit as st

import ui

st.set_page_config(
    page_title="Retention case file", page_icon=":material/folder_open:", layout="wide"
)
ui.setup()

decision = ui.load("decision")
assumptions = decision["assumptions"]

with st.sidebar:
    st.caption("ASSUMPTIONS · the data has no campaign records")
    st.select_slider(
        "Save rate",
        options=assumptions["save_rates"],
        value=0.15,
        format_func=lambda v: f"{v:.0%}",
        key="save_rate",
        help="Share of lost customers a call wins back. Not measured; pick what you believe.",
    )
    st.number_input(
        "Cost per call (£)",
        min_value=0.0,
        max_value=100.0,
        value=float(assumptions["cost_per_contact"]),
        step=1.0,
        key="cost",
    )

pages = [
    st.Page("pages/briefing.py", title="Briefing", icon=":material/call:", default=True),
    st.Page("pages/case_001.py", title="Case 001", icon=":material/policy:"),
    st.Page("pages/benchmark.py", title="Benchmark", icon=":material/leaderboard:"),
    st.Page("pages/customer.py", title="Customer", icon=":material/person_search:"),
    st.Page("pages/segments.py", title="Segments", icon=":material/donut_small:"),
    st.Page("pages/about.py", title="About the data", icon=":material/info:"),
]
st.navigation(pages).run()
