"""Every figure in the README, and the headline tables in docs/, must match ``results/``.

Each claim is a piece of text rendered from a results file, so a rerun that moves a number fails
here until the page is updated. For the README the check also runs the other way: once the verified
claims and the listed definitions are taken out, no digit may be left over.
"""

import json
import re
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from retention.config import load_bench_config, load_config, load_data_config

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


BENCH, DECISION, SEGMENTS = load("bench"), load("decision"), load("segments")
AUTOPSY, CLEANING, LEAKS = load("autopsy"), load("cleaning"), load("leakage_bench_v1")
SUMMARY: dict[str, Any] = BENCH["summary"]
CONTENDERS = list(SUMMARY["verdict"]["models"])
GRID: list[dict[str, Any]] = DECISION["evaluation"]["grid"]


def normalise(text: str) -> str:
    """Drop emphasis and line breaks, so a claim matches however the page wraps or styles it."""
    return " ".join(text.replace("*", "").split())


def page(name: str) -> str:
    return normalise((ROOT / name).read_text(encoding="utf-8"))


def money(value: float) -> str:
    return f"{'−' if value < 0 else ''}£{abs(value):,.0f}"


def mean(model: str, metric: str) -> float:
    return SUMMARY[model][metric]["mean"]


def spread(model: str, metric: str) -> str:
    s = SUMMARY[model][metric]
    return f"{s['mean']:.3f} ± {s['std']:.3f}"


def cell(budget: float, save_rate: float) -> dict[str, Any]:
    return next(r for r in GRID if (r["budget"], r["save_rate"]) == (budget, save_rate))


def kept(models: list[str]) -> str:
    shares = [s for m in models for s in SUMMARY[m]["top_list_kept"]]
    return f"{min(shares) * 100:.0f}–{max(shares) * 100:.0f}%"


def ece_range() -> str:
    values = [mean(m, "ece") for m in CONTENDERS]
    return f"{min(values):.3f}–{max(values):.3f}"


def active_share(budget: float) -> str:
    """Render what the fairer naive list earns, as a share of the plan, across save rates."""
    ratios = [
        r["top_k_active_net_value"] / r["plan_net_value"] for r in GRID if r["budget"] == budget
    ]
    return f"{min(ratios) * 100:.0f}–{max(ratios) * 100:.0f}%"


def readme_claims() -> list[str]:
    ten = cell(0.10, 0.15)
    clean = sum(r["leak"] == "clean" for r in LEAKS["records"])
    strengths = LEAKS["protocol"]["strengths"]
    lightgbm_christmas = BENCH["folds"][-1]["scores"]["lightgbm"]["ece"]
    rows = [
        ("Recent spend only (no churn signal at all)", "value_only"),
        ("Recency rule, tuned on past data", "recency_rule"),
        ("Weibull survival model", "weibull_aft"),
        ("BG/NBD (4 parameters, never sees a label)", "bg_nbd"),
        ("LightGBM, calibrated", "lightgbm"),
    ]
    return [
        f"scored on {DECISION['evaluation']['cutoff']}",
        f"cost ({money(DECISION['assumptions']['cost_per_contact'])}) are assumptions",
        f"Call {ten['max_contacts']} customers ({ten['budget']:.0%}) chosen by",
        f"| Highest probability of leaving | {money(ten['top_k_net_value'])} |",
        "| Highest probability, among customers who spent recently | "
        f"{money(ten['top_k_active_net_value'])} |",
        f"| Expected net value | {money(ten['plan_net_value'])} |",
        *(
            f"| {label} | {mean(m, 'capture@10'):.1%} | {mean(m, 'roc_auc'):.3f} |"
            for label, m in rows
        ),
        f"Only {kept(CONTENDERS)} of a model's top-10% list",
        f"Mean calibration error is {ece_range()}",
        f"worst over Christmas ({lightgbm_christmas:.3f})",
        *(
            f"| {s['name']} | {s['customers']:,} | {s['revenue_share']:.1%} | "
            f"{s['churn_rate_next_90d']:.1%} |"
            for s in SEGMENTS["segments"]
        ),
        f"at {sum(len(v) for v in strengths.values())} strengths",
        f"in {LEAKS['protocol']['replicates']} of {LEAKS['protocol']['replicates']} replicates",
        f"no false alarm in {clean} clean resamples",
        f"{CLEANING['rows_in']:,} rows -> {CLEANING['rows_out']:,} clean lines",
    ]


# Numbers in the README that are not results: settings, citations and names. Each group says where
# the value is defined; the settings are checked in ``test_settings_quoted_in_the_readme``.
README_DEFINITIONS = [
    # configs/default.toml, configs/bench.toml
    "over the next 90 days",
    "in the next 90 days",
    "Save rate (15%)",
    "from 5% to 30% save rate and 5% to 20% of customers called",
    "Call the top 10%",
    "paired-bootstrap 95% interval",
    "against a 0.05 goal",
    "adjusted Rand ≥ 0.7",
    "above ROC-AUC 0.95",
    # Facts about the study design and the sources.
    "cutoffs across 2011",
    "Lee, 2005",
    "Chen, D. (2012)",
    "10.24432/C5CG6D",
    "dataset/502/",
    "CC BY 4.0",
    "github.com/azzs11/",
    # Checked by a test of their own below, or by the coverage gate in pyproject.toml.
    "355 days",
    "£6,208 at stake",
    "weaker than correlation 0.8",
    "up to 0.15",
    "about 10 seconds",
    "at least 85% of the code",
    "leakage_bench_v1.md",
]


def test_readme_matches_results() -> None:
    text = page("README.md")
    missing = [c for c in readme_claims() if normalise(c) not in text]
    assert not missing, "README.md does not say:\n" + "\n".join(missing)


def test_readme_has_no_unaccounted_number() -> None:
    text = page("README.md")
    for known in [*readme_claims(), *README_DEFINITIONS]:
        assert normalise(known) in text, f"no longer in README.md: {known}"
        text = text.replace(normalise(known), " ")
    left = [text[max(0, m.start() - 40) : m.end() + 40] for m in re.finditer(r"\d[\d.,]*", text)]
    assert not left, "numbers in README.md with no source:\n" + "\n".join(left)


def test_settings_quoted_in_the_readme() -> None:
    bench = load_bench_config()
    assert load_config().horizon_days == 90
    assert bench.too_good_auc == 0.95
    assert min(bench.budgets) == 0.10
    assert {c.year for c in bench.test_cutoffs} == {2011}
    assert len(bench.test_cutoffs) == 4
    rates, budgets = {r["save_rate"] for r in GRID}, {r["budget"] for r in GRID}
    assert (min(rates), max(rates), min(budgets), max(budgets)) == (0.05, 0.30, 0.05, 0.20)


def test_readme_statements_hold() -> None:
    """The sentences without a number to match still make claims; check those directly."""
    assert not DECISION["evaluation"]["plan_beats_top_k"]["losses"]
    assert all(m["beats_baseline"] for m in SUMMARY["verdict"]["models"].values())
    # Recency rule: about one point ahead of spend alone, clear of noise at one cutoff only.
    assert 0.005 < mean("recency_rule", "capture@10") - mean("value_only", "capture@10") < 0.015
    gains = [f["gain_over_recency_rule_95ci"]["value_only"] for f in BENCH["folds"]]
    assert sum(high < 0 for _, high in gains) == 1
    # BG/NBD is best on ranking and Brier; LightGBM is worst calibrated in the last fold.
    models = [*CONTENDERS, "recency_rule", "value_only"]
    assert max(models, key=lambda m: mean(m, "roc_auc")) == "bg_nbd"
    assert max(models, key=lambda m: mean(m, "pr_auc")) == "bg_nbd"
    assert min(models, key=lambda m: mean(m, "brier")) == "bg_nbd"
    assert max(BENCH["folds"], key=lambda f: f["scores"]["lightgbm"]["ece"]) is BENCH["folds"][-1]
    # Quoted reasons are real rows of the published list.
    scores = pl.read_parquet(RESULTS / "live_scores.parquet")
    reasons = set(scores["reasons"].explode().to_list())
    assert {
        "usually 355 days between orders",
        "too few orders to know their usual rhythm",
        "£6,208 at stake",
    } <= reasons


def test_readme_leakage_statements_hold() -> None:
    records: list[dict[str, Any]] = LEAKS["records"]
    clean = {r["replicate"]: r["roc_auc"] for r in records if r["leak"] == "clean"}
    before = set(LEAKS["protocol"]["checks_before"])
    assert not any(r["failed"] for r in records if r["leak"] == "clean")
    assert all(r["failed"] for r in records if r["leak"] != "clean")

    def missed(leak: str) -> set[float]:
        """Strengths the original checks caught in no replicate."""
        rows = [r for r in records if r["leak"] == leak]
        caught = {r["strength"] for r in rows if before & set(r["failed"])}
        return {r["strength"] for r in rows} - caught

    strengths = LEAKS["protocol"]["strengths"]
    assert missed("label_proxy") == {s for s in strengths["label_proxy"] if s < 0.8}
    assert missed("target_encoding") == set(strengths["target_encoding"])
    assert missed("backdated_refunds") == set(strengths["backdated_refunds"])
    assert missed("duplicate_join") == {0.01}
    strongest = [
        r["roc_auc"] - clean[r["replicate"]]
        for r in records
        if r["leak"] == "label_proxy" and r["strength"] == 0.7
    ]
    assert f"{sum(strongest) / len(strongest):.2f}" == "0.15"


def benchmark_claims() -> list[str]:
    claims = [
        f"| {m} | {spread(m, 'capture@10')} | {spread(m, 'capture@20')} | "
        f"{'0.500' if m == 'value_only' else spread(m, 'roc_auc')} | {mean(m, 'pr_auc'):.3f} | "
        f"{mean(m, 'brier'):.3f} | {mean(m, 'ece'):.3f} | {kept([m])} |"
        for m in ["value_only", "recency_rule", "bg_nbd", "lightgbm", "weibull_aft"]
    ]
    order = ["bg_nbd", "lightgbm", "weibull_aft", "value_only"]
    for fold in BENCH["folds"]:
        ci = fold["gain_over_recency_rule_95ci"]
        cells = " | ".join(f"[{ci[m][0]:.3f}, {ci[m][1]:.3f}]" for m in order)
        claims.append(f"| {fold['cutoff']} | {cells} |".replace("-0.", "−0."))
    last = BENCH["folds"][-1]
    return [
        *claims,
        f"Only {kept(CONTENDERS)} of a model's top-10% list",
        f"Mean ECE is {ece_range()} against a target of 0.05",
        f"for LightGBM ({last['scores']['lightgbm']['ece']:.3f}) and the recency rule "
        f"({last['scores']['recency_rule']['ece']:.3f}): churn there is {last['churn_rate']:.0%}",
    ]


def decision_claims() -> list[str]:
    live = DECISION["live"]
    best = max(live["net_value_curve"]["points"], key=lambda p: p["expected_net_value"])
    rows = [
        f"{money(r['plan_net_value'])} | {money(r['top_k_active_net_value'])} | "
        f"{money(r['top_k_net_value'])} |"
        for r in GRID
        if r["save_rate"] in {0.05, 0.15, 0.30}
    ]
    return [
        *rows,
        f"ahead in all {len(GRID)} cells",
        f"only {active_share(0.05)} of what the plan earns at a 5% budget and "
        f"{active_share(0.10)} at 10%",
        f"Scored at {live['cutoff']}, the day after the data ends: "
        f"{live['customers']:,} customers, £{live['value_at_risk_total'] / 1e6:.2f}M of spend",
        f"the model expects £{live['expected_loss_total'] / 1e3:.0f}k",
        f"£{best['expected_net_value'] / 1e3:.0f}k with {best['contacts']:,} contacts",
        f"(ECE {DECISION['evaluation']['model_metrics']['ece']:.3f};",
    ]


def model_card_claims() -> list[str]:
    at_cutoff = DECISION["evaluation"]["model_metrics"]
    return [
        f"10% {spread('lightgbm', 'capture@10')}, ROC-AUC {spread('lightgbm', 'roc_auc')}, "
        f"ECE {spread('lightgbm', 'ece')}",
        f"ROC-AUC {at_cutoff['roc_auc']:.3f}, capture {at_cutoff['capture@10']:.3f}, "
        f"ECE {at_cutoff['ece']:.3f}",
        # The honest pipeline trains on every registered feature, so its importances count them.
        f"{len(AUTOPSY['honest']['feature_importances'])} behavioural features",
    ]


def autopsy_claims() -> list[str]:
    honest, legacy = AUTOPSY["honest"], AUTOPSY["legacy"]
    return [
        f"| Customers | {legacy['customers']:,} | {legacy['customers']:,} |",
        f"| Importance: Recency | 0.72 | {legacy['feature_importances']['Recency']:.3f} |",
        f"| Customers | {honest['customers']:,} |",
        f"| Churn rate | {honest['churn_rate']:.1%} |",
        f'{honest["accuracy"]:.1%} (always predicting "churn": '
        f"{honest['majority_class_accuracy']:.1%})",
        f"| Held-out ROC-AUC | {honest['roc_auc']:.3f} |",
        f"| Recency alone, ROC-AUC | {honest['recency_only_roc_auc']:.3f} |",
    ]


def data_claims() -> list[str]:
    cancelled = CLEANING["cancellations"]
    removed = {s["step"]: s["removed"] for s in CLEANING["steps"]}
    return [
        f"leaving {CLEANING['rows_in']:,} rows",
        load_data_config().sha256,
        *(
            f"{removed[step]:,} |"
            for step in ("missing_customer_id", "non_product_code", "exact_duplicate")
        ),
        f"| {removed['non_positive_price']:,} |",
        f"| {removed['unbacked_cancellation']:,} |",
        f"Result: {CLEANING['rows_out']:,} lines. Of {cancelled['lines']:,} cancellation lines, "
        f"{cancelled['fully_matched']:,} were fully and {cancelled['partially_matched']:,} "
        "partially matched",
    ]


@pytest.mark.parametrize(
    ("name", "claims"),
    [
        ("docs/benchmark.md", benchmark_claims()),
        ("docs/decision.md", decision_claims()),
        ("docs/model-card.md", model_card_claims()),
        ("docs/autopsy.md", autopsy_claims()),
        ("DATA.md", data_claims()),
    ],
)
def test_docs_match_results(name: str, claims: list[str]) -> None:
    text = page(name)
    missing = [c for c in claims if normalise(c) not in text]
    assert not missing, f"{name} does not say:\n" + "\n".join(missing)


def test_every_result_names_its_inputs() -> None:
    expected = load_data_config().sha256
    for path in sorted(RESULTS.glob("*.json")):
        provenance = json.loads(path.read_text(encoding="utf-8")).get("provenance", {})
        assert provenance.get("data_sha256") == expected, path.name
        assert {"seed", "git_commit", "libraries", "python"} <= provenance.keys(), path.name
