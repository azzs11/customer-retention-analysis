-- Days from the first purchase to the cutoff.
SELECT customer_id,
       date_diff('day', min(invoice_ts), $cutoff) AS tenure_days
FROM tx_before
WHERE NOT is_cancellation
GROUP BY customer_id
