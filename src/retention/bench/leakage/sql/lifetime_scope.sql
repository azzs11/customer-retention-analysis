-- (b) Lifetime aggregates that ignore the cutoff: the scope read by the order-count and spend
-- queries runs $lag_days past the cutoff. Recency, tenure and the rest keep the honest scope.
CREATE OR REPLACE TEMP TABLE tx_before AS
SELECT * FROM tx
WHERE invoice_ts < $cutoff + to_days(CAST($lag_days AS INTEGER));
