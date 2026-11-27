# 0003 · Cancellations as dated lines, not netted into the original order

**Status:** accepted · November 2026

**Context.** The original notebook dropped cancellations, so cancelled orders still counted as spend
(customer 12346: £77,353 gross, £169 net). The plan said to "net cancellations against their
original invoices". Doing that literally, by reducing the original line, writes a future event
into the past: a feature computed at a cutoff between the order and its cancellation would already
see the refund. That is time leakage.

**Decision.** Keep each cancellation as its own line, dated when it happened, with negative quantity
and amount. Match it only to purchases of the same customer and product dated at or before it,
consuming the most recent lots first, clip it to the quantity bought, and value it at the price
originally paid. Cancellations with no earlier matching purchase are dropped and counted.
Features sum lines strictly before the cutoff, so netting happens exactly when it became known.

**Consequences.** Net spend is never negative and never uses future information; property tests
assert both. `gross_revenue`, `net_revenue` and `return_rate` are separate features.
Valuing at the original price (rather than the price on the cancellation line) was forced by a
Hypothesis counterexample where mismatched prices produced negative net spend.
