-- Buy-till-you-die summary on purchase *days* (Fader, Hardie & Lee 2005), in days:
--   btyd_x  = repeat purchase days (distinct purchase days - 1)
--   btyd_tx = first purchase day -> last purchase day
--   btyd_T  = first purchase day -> cutoff
WITH days AS (
    SELECT DISTINCT customer_id, CAST(invoice_ts AS DATE) AS d
    FROM tx_before
    WHERE NOT is_cancellation
)
SELECT customer_id,
       count(*) - 1                                       AS btyd_x,
       date_diff('day', min(d), max(d))                   AS btyd_tx,
       date_diff('day', min(d), CAST($cutoff AS DATE))    AS btyd_T
FROM days
GROUP BY customer_id
