-- Gross spend, spend net of cancellations known by the cutoff, and average order value.
SELECT customer_id,
       sum(amount) FILTER (WHERE NOT is_cancellation)                AS gross_revenue,
       sum(amount)                                                   AS net_revenue,
       sum(amount) FILTER (WHERE NOT is_cancellation)
           / count(DISTINCT invoice) FILTER (WHERE NOT is_cancellation) AS avg_order_value
FROM tx_before
GROUP BY customer_id
