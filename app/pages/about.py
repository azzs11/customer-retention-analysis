"""Where the numbers come from, and what they cannot tell you."""

from __future__ import annotations

import streamlit as st

import ui

decision = ui.load("decision")
prov = decision["provenance"]

ui.header(
    "About",
    "The data and its limits",
    "Every number in this app is read from files the pipeline wrote; nothing is computed from a model here.",
)

st.subheader("Data", anchor=False)
st.markdown(
    "[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): every transaction of a "
    "UK online gift retailer from December 2009 to December 2011. Chen, D. (2012), UCI Machine Learning "
    "Repository, [doi:10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D). Licensed CC BY 4.0."
)

st.subheader("Provenance", anchor=False)
st.markdown(
    f"- Data checksum (SHA-256): <span class='mono'>{prov['data_sha256'][:16]}…</span>\n"
    f"- Code version: <span class='mono'>{prov['git_commit'][:10]}</span>\n"
    f"- Seed: <span class='mono'>{prov['seed']}</span> · Python {prov['python']}",
    unsafe_allow_html=True,
)

st.subheader("Limits", anchor=False)
st.markdown(
    "- One retailer, two years, four test cutoffs.\n"
    "- **No campaign data.** Nobody knows whether a call would change a customer's mind; the save rate is your assumption.\n"
    "- Value at risk is past spend, not a forecast.\n"
    "- Calibration is weakest over Christmas, when customers behave unlike any training period.\n"
    "- Intended for ranking whom to contact; not for pricing, credit or any other decision about a person."
)
