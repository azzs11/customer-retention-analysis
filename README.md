# Customer Retention Analysis

**Calling the customers most likely to leave loses money.** Most of them have already gone, with
nothing left to save. This project ranks customers by something more useful: the revenue a
retention call can still win back. It is built on two years of real transactions from a UK online
retailer, and it refuses to run if any feature could see the future.

[![ci](https://github.com/azzs11/customer-retention-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/azzs11/customer-retention-analysis/actions/workflows/ci.yml)

---

## Whom to call

A call is worth *save rate × risk × value at risk − cost*. The list is built in that order and
stops when a call stops paying for itself. Tested where the outcome is known: scored on
2011-09-10 with a model trained only on earlier data, then checked against what customers actually
did over the next 90 days. Save rate (15%) and cost (£5) are assumptions; the data has no
campaign records.

| Call 526 customers (10%) chosen by | Would have earned |
|---|---|
| Highest probability of leaving | −£2,630 |
| Highest probability, among customers who spent recently | £10,643 |
| **Expected net value** | **£22,493** |

The value-aware list wins in every cell of a grid from 5% to 30% save rate and 5% to 20% of
customers called. Every customer on it comes with reasons in plain words, from exact TreeSHAP
values: *"usually 355 days between orders"*, *"too few orders to know their usual rhythm"*,
*"£6,208 at stake"*. [How it works](docs/decision.md) · [model card](docs/model-card.md)

## What the data says

Four cutoffs across 2011. Every model trains only on the past. Call the top 10% each model flags:
how much of the revenue that is actually lost sits in that list?

| Ranking by | Lost revenue caught | ROC-AUC |
|---|---|---|
| Recent spend only (no churn signal at all) | 39.7% | 0.500 |
| Recency rule, tuned on past data | 40.9% | 0.758 |
| Weibull survival model | 54.9% | 0.794 |
| **BG/NBD** (4 parameters, never sees a label) | **55.9%** | **0.804** |
| LightGBM, calibrated | 56.4% | 0.790 |

*Mean of four cutoffs. For every model and every cutoff, the paired-bootstrap 95% interval of the
gain over the recency rule is above zero.* [Full benchmark](docs/benchmark.md)

- **Recency alone finds almost no extra lost revenue.** Ranked by risk × value, the recency rule
  is about one point ahead of ignoring churn entirely, a gap clear of noise at only one of the
  four cutoffs. Recent big spenders look safe to it; the customers worth calling are the valuable
  ones who are *overdue for their usual rhythm*.
- **A probabilistic model from marketing science ties gradient boosting.** BG/NBD (Fader, Hardie &
  Lee, 2005) has the best ROC-AUC, PR-AUC and Brier score with no labels and no training snapshots.
- **The list does not keep.** Only 34–45% of a model's top-10% list is still on it at the next
  cutoff, about two months later. A campaign built once and reused mostly calls the wrong people.
- **Calibration is the open problem.** Mean calibration error is 0.061–0.083 against a 0.05 goal.
  LightGBM is worst over Christmas (0.113), when customers behave unlike any period it trained on.

## Who the customers are

Log-scaled recency, frequency and spend; *k* chosen by silhouette among solutions that survive
bootstrap refitting (adjusted Rand ≥ 0.7) and contain no tiny outlier clusters. Names are generated
from each segment's statistics. The last column is what actually happened in the next 90 days.

| Segment | Customers | Share of revenue | Bought nothing in the next 90 days |
|---|---|---|---|
| Champions | 897 | 68.7% | 15.8% |
| Needs attention | 1,566 | 22.0% | 53.8% |
| New or occasional | 720 | 4.2% | 44.9% |
| Lost | 2,073 | 5.1% | 80.2% |

## Built to be trusted

- **Nothing knows what "today" is.** Every feature is a SQL function of transactions and an
  explicit cutoff. Property tests append random future rows and check that no feature moves.
- **A Leakage Auditor gates every run.** It checks whether one feature defines the label, whether
  any feature solves the task alone, whether features change when rebuilt from pre-cutoff data,
  whether label and feature windows overlap, whether any customer appears twice, whether every
  feature comes from the registered feature code, and whether refunds are back-dated.
  A failed check, or any model above ROC-AUC 0.95, stops the run. `retention audit` adds a slower
  test: a model trained on shuffled labels must do no better than chance.
- **The checks are tested by breaking things.** Each must catch a planted leak: a label-derived
  column with an innocent name, a lifetime total that ignores the cutoff, overlapping windows,
  customers duplicated by a bad join.
- **Its reliability is measured, not assumed.** Six kinds of leak were planted in the real feature
  table at 28 strengths. The original checks missed label proxies weaker than correlation 0.8,
  target encoding, back-dated refunds and small duplications; the proxies alone inflated ROC-AUC by
  up to 0.15. With three added checks (feature provenance, refund dating, duplicate keys) it
  catches every variant in 20 of 20 replicates, with no false alarm in 50 clean resamples.
  [Leakage benchmark](results/leakage_bench_v1.md)
- **Refunds are dated, not back-dated.** A cancellation counts from the day it happened, valued at
  the price originally paid. Subtracting it from the original order would leak the future.
- **Reruns are byte-identical.** DuckDB runs single-threaded: parallel float sums changed the last
  bits between runs, enough to move a gradient-boosting result.
- **Every number here lives in [`results/`](results/)** with the seed, data checksum, git commit and
  library versions that produced it. The test suite reads this page and fails if a figure on it
  does not match.

## The case file

A small Streamlit app that reads only the published results. **Briefing**: set your own save rate
and cost per call, get the list, its expected value and the reasons, export it as CSV. Plus the
leakage audit as exhibits with evidence, the benchmark, a per-customer view and the segments.
Light and dark, readable on a phone.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
uv run retention fetch      # download Online Retail II from UCI, verify its checksum
uv run retention clean      # 1,044,848 rows -> 792,577 clean lines, every drop accounted for
uv run retention audit      # run the Leakage Auditor
uv run retention bench      # the benchmark, about 10 seconds
uv run retention segments   # stable, self-named segments
uv run retention decide     # whom to call, with reasons; saves the model as plain files
make app                    # open the case file
```

`make check` runs ruff, pyright (strict) and the test suite, which must cover at least 85% of the
code. Stuck? See [troubleshooting](docs/troubleshooting.md).

## Inside

```
src/retention/
  data/       fetch, schema validation, cleaning
  features/   one SQL file per feature group, all cut off at the same place
  audit/      the Leakage Auditor
  eval/       labels, rolling-cutoff protocol, money metrics, the benchmark
  models/     recency rule, BG/NBD, LightGBM, Weibull AFT, plain-file persistence
  decide/     expected-value contact policy and plain-language reasons
  segments.py stable, self-named segmentation
app/          the case file (reads results/ only)
docs/         method, benchmark, decision policy, model card, decision records
results/      every reported number, with provenance
```

## Data and limits

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): two years of
transactions from a UK online gift retailer. Chen, D. (2012), UCI Machine Learning Repository,
[doi:10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), licensed CC BY 4.0. Cleaning rules and
counts are in [DATA.md](DATA.md).

One retailer, two years, four test cutoffs. The data has no campaign records, so this measures
who is at risk and how much revenue they carry, not whether a call would change their mind.
Exact definitions are in [the method](docs/method.md); how this relates to other work is in
[related work](docs/related-work.md).

Code is [MIT licensed](LICENSE). To cite it, use [CITATION.cff](CITATION.cff).
