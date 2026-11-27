import numpy as np

from retention.decide.explain import phrase, top_reasons


def test_phrases() -> None:
    assert phrase("recency_days", 12.0) == "last purchase 12 days ago"
    assert phrase("gap_trend", float("nan")) == "too few orders to know their usual rhythm"
    assert phrase("btyd_T", float("nan")) == "no btyd T yet"
    assert phrase("mystery", 2.5) == "mystery = 2.5"


def test_only_risk_raising_reasons_then_the_stake() -> None:
    contrib = np.array([[0.5, -2.0, 0.1, 0.0], [-0.3, -0.1, -0.2, 0.0]])
    values = np.array([[200.0, 3.0, np.nan], [5.0, 9.0, 1.0]])
    features = ["recency_days", "frequency", "mean_gap_days"]
    reasons = top_reasons(contrib, values, features, 2, value_at_risk=np.array([0.0, 950.0]))
    assert reasons[0] == ["last purchase 200 days ago", "too few orders to know their usual rhythm"]
    assert reasons[1] == ["nothing in their behaviour raises risk", "£950 at stake"]


def test_duplicate_phrasings_collapse() -> None:
    contrib = np.array([[0.4, 0.3, 0.0]])
    values = np.array([[np.nan, np.nan]])
    assert top_reasons(contrib, values, ["mean_gap_days", "std_gap_days"], 3) == [
        ["too few orders to know their usual rhythm"]
    ]
