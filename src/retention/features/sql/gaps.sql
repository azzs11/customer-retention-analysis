-- Statistics of the gaps (in days) between distinct purchase days.
-- NULL when a customer has fewer gaps than a statistic needs.
WITH days AS (
    SELECT DISTINCT customer_id, CAST(invoice_ts AS DATE) AS d
    FROM tx_before
    WHERE NOT is_cancellation
),
gaps AS (
    SELECT customer_id, d,
           date_diff('day', lag(d) OVER (PARTITION BY customer_id ORDER BY d), d) AS gap
    FROM days
)
SELECT customer_id,
       avg(gap)                                   AS mean_gap_days,
       stddev_samp(gap)                           AS std_gap_days,
       arg_max(gap, d) FILTER (WHERE gap IS NOT NULL) AS last_gap_days,
       arg_max(gap, d) FILTER (WHERE gap IS NOT NULL) / nullif(avg(gap), 0) AS gap_trend
FROM gaps
GROUP BY customer_id
