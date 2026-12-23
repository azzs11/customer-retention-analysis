"""Shared building blocks: data loading, Notion-style blocks, and the chart theme.

The app only reads files in ``results/``; it never trains or recomputes a model.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any

import altair as alt
import polars as pl
import streamlit as st


def results_dir() -> Path:
    """Return the folder the app reads from (overridable for tests and deployments)."""
    default = Path(__file__).resolve().parents[1] / "results"
    return Path(os.environ.get("RETENTION_RESULTS_DIR", str(default)))


FILES = {
    "autopsy": ("autopsy.json", "uv run retention audit"),
    "bench": ("bench.json", "uv run retention bench"),
    "segments": ("segments.json", "uv run retention segments"),
    "decision": ("decision.json", "uv run retention decide"),
}

HELP = (
    "https://github.com/azzs11/customer-retention-analysis/blob/main/docs/troubleshooting.md"
    "#{anchor}"
)

CSS = """
<style>
.block-container {max-width: 1080px; padding-top: 2.2rem;}
h1 {letter-spacing: -0.02em; margin-bottom: 0.2rem;}
h2, h3 {letter-spacing: -0.01em;}
.eyebrow {font-size: 0.78rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--st-gray-text-color, #787774); margin-bottom: 0.1rem;}
.lede {font-size: 1.08rem; line-height: 1.6; opacity: 0.86; max-width: 46rem;}
.callout {display: flex; gap: 0.75rem; padding: 0.9rem 1rem; border-radius: 6px; margin: 0.6rem 0 1rem;
  background: var(--callout-bg); line-height: 1.55;}
.callout .icon {font-size: 1.1rem; line-height: 1.4;}
.callout.gray {--callout-bg: rgba(120,119,116,0.10);}
.callout.red {--callout-bg: rgba(212,76,71,0.12);}
.callout.green {--callout-bg: rgba(68,131,97,0.12);}
.callout.blue {--callout-bg: rgba(35,131,226,0.10);}
.verdict {font-family: "Source Serif 4", Georgia, serif; font-size: 1.12rem; line-height: 1.6;}
.tile {padding: 0.25rem 0 0.4rem;}
.tile .label {font-size: 0.8rem; color: var(--st-gray-text-color, #787774); margin-bottom: 0.15rem;}
.tile .value {font-size: 1.7rem; font-weight: 650; letter-spacing: -0.02em; font-variant-numeric: tabular-nums;}
.tile .note {font-size: 0.78rem; color: var(--st-gray-text-color, #787774);}
.mono {font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 0.88em;}
.reason {margin: 0.15rem 0;}
@media (max-width: 640px) {.block-container {padding-left: 1rem; padding-right: 1rem;}
  .tile .value {font-size: 1.35rem;}}
</style>
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap" rel="stylesheet">
"""

STATUS_BADGE = {"PASS": "green", "FAIL": "red", "WARN": "orange", "SKIP": "gray"}


def help_link(anchor: str) -> str:
    """Link an error to its entry in the troubleshooting guide."""
    return f"<a href='{HELP.format(anchor=anchor)}' target='_blank'>What to do</a>"


def setup() -> None:
    """Inject page styling once per run."""
    st.html(CSS)


def load(name: str) -> dict[str, Any]:
    """Load one results file, or stop the page with the exact command that creates it."""
    filename, command = FILES[name]
    path = results_dir() / filename
    if not path.exists():
        callout(
            f"<b>{filename}</b> is missing. Create it with <span class='mono'>{command}</span>. "
            + help_link("the-app-says-a-results-file-is-missing"),
            "red",
            "⚠",
        )
        st.stop()
    return _read_json(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def _read_json(path: str, _mtime: float) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def live_scores() -> pl.DataFrame:
    """Return the scored customer list written by ``retention decide``."""
    path = results_dir() / "live_scores.parquet"
    if not path.exists():
        callout(
            "<b>live_scores.parquet</b> is missing. Create it with <span class='mono'>uv run retention decide</span>. "
            + help_link("the-app-says-a-results-file-is-missing"),
            "red",
            "⚠",
        )
        st.stop()
    return _read_parquet(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def _read_parquet(path: str, _mtime: float) -> pl.DataFrame:
    return pl.read_parquet(path)


def audit_passed() -> bool:
    """Return True when the honest pipeline and every bench fold passed the audit."""
    autopsy, bench = load("autopsy"), load("bench")
    folds_ok = all(a["status"] != "FAIL" for f in bench["folds"] for a in f["audit"])
    return bool(autopsy["audit"]["honest"]["passed"]) and folds_ok


def header(eyebrow: str, title: str, lede: str) -> None:
    """Page title block: small label, title, one-paragraph lede."""
    st.html(f"<div class='eyebrow'>{html.escape(eyebrow)}</div>")
    st.title(title, anchor=False)
    st.html(f"<p class='lede'>{lede}</p>")


def callout(body: str, tone: str = "gray", icon: str = "💡") -> None:
    """Render a Notion-style callout. ``body`` is trusted HTML built by this app."""
    st.html(f"<div class='callout {tone}'><div class='icon'>{icon}</div><div>{body}</div></div>")


def verdict(text: str) -> None:
    """Serif verdict paragraph inside a callout."""
    callout(f"<div class='verdict'>{text}</div>", "gray", "§")


def tile(label: str, value: str, note: str = "") -> None:
    """Render a quiet stat tile: label, big number, optional note."""
    st.html(
        f"<div class='tile'><div class='label'>{html.escape(label)}</div>"
        f"<div class='value'>{html.escape(value)}</div>"
        f"<div class='note'>{html.escape(note)}</div></div>"
    )


def badge(status: str) -> str:
    """Return markdown for a coloured status pill that always carries its word."""
    return f":{STATUS_BADGE.get(status, 'gray')}-badge[{status}]"


def money(value: float) -> str:
    """Format pounds with thousands separators; negatives as −£."""
    return f"−£{abs(value):,.0f}" if value < 0 else f"£{value:,.0f}"


def is_dark() -> bool:
    """Return whether the viewer is in dark mode (falls back to light)."""
    try:
        return st.context.theme.type == "dark"
    except AttributeError:  # older runtimes or bare test contexts
        return False


def palette() -> dict[str, str]:
    """Return validated chart colours for the current mode."""
    if is_dark():
        return {
            "accent": "#338ced",
            "muted": "#6b6b6b",
            "ink": "#9b9b9b",
            "series": "#338ced,#e76624,#00a888,#d28e05,#e24d8b",
        }
    return {
        "accent": "#257de0",
        "muted": "#b4b4b0",
        "ink": "#787774",
        "series": "#257de0,#f47230,#00b894,#f2a600,#ee7fac",
    }


def chart(c: alt.Chart | alt.LayerChart | alt.FacetChart) -> None:
    """Render with the app theme: recessive axes, no chart border, readable labels."""
    themed = c.configure_view(strokeWidth=0).configure_axis(  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
        grid=True,
        gridOpacity=0.35,
        domain=False,
        tickSize=0,
        labelPadding=6,
        titleFontWeight=500,
        labelLimit=240,
    )
    st.altair_chart(themed, width="stretch")
