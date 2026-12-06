-- (c) Overlapping windows: "churned" = no purchase in [$label_start, $label_end), where the
-- label window starts before the cutoff that ends the feature window.
WITH buyers AS (
    SELECT DISTINCT customer_id
    FROM tx
    WHERE NOT is_cancellation
      AND invoice_ts >= $label_start
      AND invoice_ts < $label_end
)
SELECT snap.customer_id,
       CAST(buyers.customer_id IS NULL AS TINYINT) AS churned
FROM snap
LEFT JOIN buyers USING (customer_id)
ORDER BY snap.customer_id
