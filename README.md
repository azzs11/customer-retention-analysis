# The churn model that was 100% accurate

In January 2026 this repository claimed a customer-churn model with **100% accuracy**.
It was wrong. Working out exactly *why*, and what an honest model can actually do, turned
out to be far more interesting than the original project.

This is that investigation: a leakage audit of my own work, a time-honest benchmark on two years
of real transactions, and a different question at the end. Not *who has left?* but
*whose revenue can a retention call still save?*

[![ci](https://github.com/azzs11/customer-retention-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/azzs11/customer-retention-analysis/actions/workflows/ci.yml)

---

## The bug, in two lines

```python
rfm["Churned"] = (rfm["Recency"] > 90).astype(int)  # the label
features = ["Recency", "Frequency", "Monetary", ...]  # the first model input
```

The answer was one of the questions. A Random Forest only had to learn a single threshold on
`Recency`, and it did. Features and label were also measured on the same day, so the model
was describing customers who had *already* gone, not predicting who *would*.

## Case 001: the evidence

The original notebooks contain no training code, so the pipeline was rebuilt from what survived:
the notebook cells, the app's feature order, and the saved model, whose settings were read
from the pickle's opcodes without ever loading it.

| Exhibit | Original repo | Rebuilt |
|---|---|---|
| Customers / "churned" | 4,338 / 1,449 | 4,338 / 1,449 |
| Held-out accuracy | 100% | 100% |
| Importance of `Recency` | 0.72 | 0.719 |
| Importance of `AvgDaysBetweenPurchases` | 0.20 | 0.206 |

<img src="legacy/outputs/figures/feature_importance.png" alt="The original feature-importance chart: Recency 0.72" width="560">

*The original chart. The rebuild reproduces it to two decimal places.*

Then the **Leakage Auditor**, a set of checks written for this repo and each tested against a
deliberately planted leak, was run on both versions:

| Check | Original | Honest redo |
|---|---|---|
| Does one threshold on one feature reproduce the label? | **FAIL** (Recency, 1.000) | pass |
| Does any single feature solve the task alone? | **FAIL** (AUC 1.000) | pass (best: 0.762) |
| Do features change if rebuilt from pre-cutoff data only? | n/a | pass |
| Does the label window start after the features stop? | **FAIL** | pass |
| Does a model beat chance on shuffled labels? | pass | pass |
| Is the headline score plausible? | **FAIL** (100%) | pass (AUC 0.775) |

Full write-up: [docs/autopsy.md](docs/autopsy.md).

## What an honest model finds

Features use only transactions before a cutoff date. The label asks whether the customer buys
anything in the **next 90 days**. Four cutoffs across 2011, every model trained only on the past,
and customers ranked by **expected lost revenue** (risk × what they spent in the last 90 days).

**Contact the top 10% of customers each model flags. How much of the revenue that is actually
lost sits in that list?**

| Ranking by | Lost revenue captured | ROC-AUC |
|---|---|---|
| Recent spend only (no churn signal at all) | 39.7% | 0.500 |
| Recency rule, tuned on past data | 40.9% | 0.758 |
| Weibull survival model | 54.9% | 0.794 |
| **BG/NBD** (4 parameters, never sees a label) | **55.9%** | **0.804** |
| LightGBM, calibrated | 56.4% | 0.790 |

*Mean of four cutoffs. For every model and every cutoff, the paired-bootstrap 95% interval of the
gain over the recency rule is above zero.* [Full benchmark](docs/benchmark.md).

Three things I did not expect:

- **Recency, the feature that "explained" the original model, finds no lost revenue on its own.**
  Ranked by risk × value, the recency rule does no better than ignoring churn entirely. Recent
  big spenders look safe to it; the customers worth calling are the valuable ones who are
  *overdue for their usual rhythm*, and that needs frequency and gap information.
- **A 1980s-style probabilistic model ties gradient boosting.** BG/NBD (Fader, Hardie & Lee, 2005)
  has the best ROC-AUC, PR-AUC and Brier score, with no labels and no training snapshots.
- **The contact list is unstable.** Only 20–29% of a top-10% list survives to the next cutoff two
  months later. A retention campaign built once and reused would mostly call the wrong people.

And one target missed: mean calibration error is 0.061–0.083 against a goal of 0.05, worst over
the Christmas season, when customers behave unlike any period the models trained on.

## Whom to call

Knowing who will leave is not the same as knowing whom to call. A contact is worth
*save rate × risk × value at risk − cost*, so the list is built in that order and stops when a
call stops paying for itself. Tested where the outcome is known (2011-09-10, model trained only
on earlier data), with an **assumed** 15% save rate and £5 per call:

| Call 526 customers (10%) chosen by | Would have earned |
|---|---|
| Highest probability of leaving | −£2,630 |
| Highest probability, among customers who spent recently | £10,643 |
| **Expected net value** | **£22,493** |

The most likely leavers have mostly gone already and have nothing left to lose; calling them only
costs. The value-aware list wins in every cell of a grid from 5% to 30% save rate and 5% to 20% of
customers contacted. Each customer on the live list comes with reasons in plain words
("usually 355 days between orders", "£6,208 at stake"), from exact TreeSHAP values.
[How it works](docs/decision.md) · [model card](docs/model-card.md)

## Who the customers are

Segments from log-scaled recency, frequency and spend, with *k* chosen by silhouette among
solutions that survive bootstrap refitting (adjusted Rand ≥ 0.7) and have no tiny outlier
clusters. Names are generated from each segment's statistics, not chosen by hand. The churn
column is what actually happened in the 90 days after the cutoff.

| Segment | Customers | Share of revenue | Bought nothing in the next 90 days |
|---|---|---|---|
| Champions | 897 | 68.7% | 15.8% |
| Needs attention | 1,566 | 22.0% | 53.8% |
| New or occasional | 720 | 4.2% | 44.9% |
| Lost | 2,073 | 5.1% | 80.2% |

Stability across 20 bootstrap refits: ARI 0.955. The original clustering, on raw spend,
produced segments of **4** and **36** customers, an outlier artefact that a stability score
alone does not catch.

## The case file

A small Streamlit app that reads only the published results. **Briefing**: set your own save rate
and cost per call, get the list, the expected value and the reasons, export it as CSV.
**Case 001**: the autopsy as exhibits with evidence and a verdict. Plus the benchmark, a
per-customer view and the segments. Light and dark, readable on a phone.

## How it keeps itself honest

- **Nothing knows what "today" is.** Every feature is a SQL function of transactions and an
  explicit cutoff; property tests append random future rows and check that no feature moves.
- **The audit is a gate, not a report.** The benchmark runs the Auditor on every fold and stops
  if a check fails or any model scores above ROC-AUC 0.95.
- **Checks are tested by breaking things.** Each one must catch a planted leak: a label-derived
  column with an innocent name, a lifetime total that ignores the cutoff, overlapping windows,
  customers duplicated by a bad join.
- **Cancellations are dated, not back-dated.** A refund counts from the day it happened, valued
  at the price originally paid. Subtracting it from the original order would leak the future.
- **Reruns are byte-identical.** Even DuckDB runs single-threaded: parallel float sums changed
  the last bits between runs, which was enough to move a gradient-boosting result.
- **Every number above lives in [`results/`](results/)** with the seed, the data checksum, the git
  commit and library versions that produced it.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run retention fetch      # download Online Retail II from UCI, verify its checksum
uv run retention clean      # 1,044,848 rows -> 792,577 clean lines, every drop accounted for
uv run retention audit      # Case 001: rebuild the 100% model, audit it, redo it honestly
uv run retention bench      # the benchmark, about 10 seconds
uv run retention segments   # stable, self-named segments
uv run retention decide     # whom to call, with reasons; saves the model as plain files
make app                    # the case file: Briefing, Case 001, benchmark, customers, segments
```

`make check` runs ruff, pyright (strict) and the test suite (99% line coverage).

## Inside

```
src/retention/
  data/       fetch, schema validation, cleaning
  features/   one SQL file per feature group, all cut off at the same place
  audit/      the Leakage Auditor and Case 001
  eval/       labels, rolling-cutoff protocol, money metrics, the benchmark
  models/     recency rule, BG/NBD, LightGBM, Weibull AFT, plain-file persistence
  decide/     expected-value contact policy and plain-language reasons
  segments.py stable, self-named segmentation
  legacy/     the original pipeline, rebuilt and frozen as evidence
app/          the case-file dashboard (reads results/ only)
legacy/       the original notebooks, app and figures, untouched
docs/         autopsy, benchmark, decision records
results/      every reported number, with provenance
```

## Data and limits

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): two years of
transactions from a UK online gift retailer. Chen, D. (2012), UCI Machine Learning Repository,
[doi:10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), licensed CC BY 4.0. Cleaning rules and
counts are in [DATA.md](DATA.md).

One retailer, two years, four test cutoffs. The data has no campaign records, so this measures
who is at risk and how much revenue they carry, not whether a call would change their mind.
