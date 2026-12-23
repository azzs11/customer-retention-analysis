# Method

The exact definitions behind every number in this project. The settings live in
[`configs/`](https://github.com/azzs11/customer-retention-analysis/tree/main/configs); nothing here
depends on today's date.

## Time

Everything is a function of the transactions and a **cutoff** *c*, midnight at the start of a day.

| Window | Interval | Used for |
|---|---|---|
| Features | everything before *c* | What the model may know |
| Value | the 90 days before *c* | What the customer is worth |
| Label | *c* up to, not including, *c* + 90 days | What happened next |

A purchase stamped exactly at the cutoff belongs to the label, never to the features. The cutoff
filter is applied in one place, a single SQL view that every feature query reads.

## Customers and outcomes

**Customer.** Anyone with at least one purchase before the cutoff. People who left long ago stay in:
a live customer base contains them too, and a ranking that wastes calls on them should be seen to.

**Lost.** No purchase in the label window. A refund is not a purchase. This is a forecast about the
next 90 days, not a claim that the customer never returns.

**Value at risk.** Purchases minus refunds dated in the 90 days before the cutoff, floored at zero. It
is past spend, not a forecast of future spend. A customer who bought nothing in that window has a
value of zero.

**Refunds** count from the day they happened, at the price originally paid
([ADR 0003](adr/0003-cancellations-as-dated-lines.md)).

## Ranking and money

**Expected lost revenue** is P(lost) × value at risk. RetentionBench ranks every model's customers by it.

**Capture at *k*%.** Take the top *k*% of customers, rounded up to a whole customer. Of all the value
at risk held by customers who were in fact lost, capture is the share held by that list:

```
capture@k = value of lost customers on the list / value of all lost customers
```

**Expected net value** of a call is *s · p · V − c*, with save rate *s*, probability of being lost
*p*, value at risk *V* and cost per call *c*. The plan calls customers in that order and stops at
the contact cap, or when the next call would lose money.

**Earned** scores a list on what then happened: save rate × value at risk of the *lost* customers
on it, minus the cost of every call. Calling someone who would have stayed costs money and earns
nothing.

**Save rate** is the chance that a call keeps a customer who would otherwise be lost. It is an
**assumption**. The data has no campaign records, so results are shown from 5% to 30%. The policy
also assumes the save rate is the same for everyone, which real campaigns
[contradict](related-work.md#who-can-be-saved).

## Training

For a test cutoff *T*, training snapshots are taken every 30 days from 2010-06-01, and one is used
only if its whole label window ends on or before *T*. Training rows are built from a table with
everything from *T* onward removed. LightGBM fits on all but the latest snapshot and calibrates on
the latest; nothing is tuned on a test period.

## Scores

| Score | Definition |
|---|---|
| ROC-AUC, PR-AUC | Ranking quality for lost against not lost, ignoring money |
| Brier | Mean squared error of the probability |
| ECE | Customers in ten equal-count bins by predicted probability; the size-weighted gap between mean prediction and actual rate |
| List kept | Share of a top-10% list that is still on the same model's list at the next cutoff |
| 95% interval | 500 paired bootstrap resamples of customers: both rankings are scored on the same resample, and the interval is of their difference |

*Beats the recency rule* means that interval lies above zero at **every** cutoff. It covers which
customers were sampled, at a cutoff that is fixed. It does not cover other retailers or years.

## Leakage checks

| Check | Fails when | Runs on |
|---|---|---|
| Label derivation | One threshold on one feature reproduces the label (balanced accuracy ≥ 0.99) | Every fold |
| Single-feature oracle | One feature alone reaches ROC-AUC 0.98; warns from 0.90 | Every fold |
| Point in time | Any feature changes when rebuilt from pre-cutoff rows only | Every fold |
| Window overlap | The label window starts before the feature window ends | Every fold |
| Duplicate keys | A customer has more than one row | Every fold |
| Feature provenance | A column was not produced by the registered feature code | Every fold |
| Refund dating | More than 2% of refund lines carry the exact time of the purchase they refund | Every fold |
| Shuffle test | A model trained on shuffled labels scores more than 0.05 above chance | `retention audit` |
| Too good to be true | ROC-AUC above 0.95 in the benchmark, or a headline score of 0.98 in the audit | Both |

How often each check catches a leak of known strength is measured in the
[leakage benchmark](https://github.com/azzs11/customer-retention-analysis/blob/main/results/leakage_bench_v1.md).
Passing them all does not prove a pipeline is clean: a leak of a kind nobody planted could still
get through.

## Segments

K-means on log-scaled, standardised recency, frequency and net spend. For each *k* from 3 to 8 the
model is refitted on 20 bootstrap resamples. A *k* qualifies if the mean adjusted Rand index is at
least 0.7 and no segment holds under 2% of customers; the qualifying *k* with the best silhouette
wins. Names come from each segment's medians ([ADR 0007](adr/0007-segmentation.md)).
