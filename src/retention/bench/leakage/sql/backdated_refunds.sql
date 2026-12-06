-- (f) Refunds back-dated to the original order: a share $share of cancellation lines take the
-- timestamp of the customer's latest earlier purchase of the same product. The transactions now
-- say the refund was known when the order was placed, so features built "before the cutoff"
-- include refunds that happened after it.
WITH original AS (
    SELECT c.row_id, max(p.invoice_ts) AS order_ts
    FROM txr AS c
    JOIN txr AS p
      ON p.customer_id = c.customer_id
     AND p.stock_code = c.stock_code
     AND NOT p.is_cancellation
     AND p.invoice_ts <= c.invoice_ts
    WHERE c.is_cancellation
    GROUP BY c.row_id
)
SELECT txr.* REPLACE (
           CASE WHEN rownoise.u < $share AND original.order_ts IS NOT NULL
                THEN original.order_ts ELSE txr.invoice_ts END AS invoice_ts
       )
FROM txr
LEFT JOIN original USING (row_id)
LEFT JOIN rownoise USING (row_id)
ORDER BY txr.row_id
