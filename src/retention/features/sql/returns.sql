-- Share of gross spend later cancelled, counting only cancellations dated before the cutoff.
SELECT customer_id,
       coalesce(-sum(amount) FILTER (WHERE is_cancellation), 0)
           / sum(amount) FILTER (WHERE NOT is_cancellation) AS return_rate
FROM tx_before
GROUP BY customer_id
