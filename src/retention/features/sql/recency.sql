-- Days from the last purchase to the cutoff.
SELECT customer_id,
       date_diff('day', max(invoice_ts), $cutoff) AS recency_days
FROM tx_before
WHERE NOT is_cancellation
GROUP BY customer_id
