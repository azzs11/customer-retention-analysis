# Whom to call

A churn score answers *who is likely to leave*. A retention budget needs a different answer:
*whose call is worth paying for*. For a customer with churn probability *p* and value at risk *V*,
a contact costing *c* that wins back a lost customer with probability *s* is worth, on average,

```
s · p · V − c
```

The policy contacts customers in order of that number and stops when it turns negative or the
contact cap is reached. Because *s* and *c* are the same for everyone, this is exactly optimal for
a cap (a property test checks it against brute force).

**The save rate is an assumption.** The data has no campaign records, so nobody can measure
whether a call would have worked. Every result is shown for save rates from 5% to 30%, with a
contact cost of £5, and the dashboard labels both as assumptions.

## Does it beat the obvious alternatives?

Evaluated at 2011-09-10, with the model trained only on earlier data, against what customers
actually did in the following 90 days. "Earned" = save rate × lost revenue reached − £5 per call.

| Contacts | Save rate | **Value-aware plan** | Top-k by probability, active customers only | Top-k by probability |
|---|---|---|---|---|
| 5% (263) | 5% | **£4,197** | £576 | −£1,315 |
| 5% | 15% | **£15,222** | £4,359 | −£1,315 |
| 5% | 30% | **£31,759** | £10,032 | −£1,315 |
| 10% (526) | 5% | **£5,744** | £1,794 | −£2,630 |
| 10% | 15% | **£22,493** | £10,643 | −£2,630 |
| 10% | 30% | **£47,617** | £23,915 | −£2,630 |
| 20% (1,052) | 5% | **£6,035** | £3,990 | −£5,244 |
| 20% | 15% | **£28,624** | £22,490 | −£5,213 |
| 20% | 30% | **£62,507** | £50,241 | −£5,167 |

The plan is ahead in all 18 cells of the full grid (`results/decision.json`).

**Why the naive list loses money.** The customers most likely to leave are mostly ones who already
left months ago, with nothing left to lose, so calling them only costs. Restricting to customers
who spent something recently is fairer, but it still earns only 14–32% of what the plan earns
at a 5% budget and 31–50% at 10%: the most at-risk active customers are usually small ones.

## The live list

Scored at 2011-12-10, the day after the data ends: 5,852 customers, £3.13M of spend in the last
90 days, of which the model expects £491k to belong to customers who will not buy again in the
next 90. At an assumed 20% save rate and £5 per call, expected net value peaks at about
**£85k with 2,627 contacts**.

Each customer on the list carries up to three reasons that *raise* their risk, from exact TreeSHAP
contributions in plain words ("usually 355 days between orders", "too few orders to know their
usual rhythm"), followed by the money at stake. A low-risk customer can still rank high because
of how much they spend; the reasons say so rather than inventing a risk.

## Limits

The model's calibration at this cutoff is weak (ECE 0.113; the Christmas quarter is unlike its
training data), so expected values are best read as a ranking. Value at risk is past spend, not a
forecast. The policy treats customers independently; it does not model saturation or channel.
