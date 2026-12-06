-- (e) Target encoding fitted on every customer's label, including the ones it will be scored
-- on. Key: the first product a customer bought before the cutoff (high cardinality).
-- Encoding = (churned in key + m * overall rate) / (customers in key + m), m = $smoothing.
WITH first_ts AS (
    SELECT customer_id, min(invoice_ts) AS ts
    FROM tx
    WHERE NOT is_cancellation AND invoice_ts < $cutoff
    GROUP BY customer_id
),
first_product AS (
    SELECT tx.customer_id, min(tx.stock_code) AS product
    FROM tx
    JOIN first_ts ON tx.customer_id = first_ts.customer_id AND tx.invoice_ts = first_ts.ts
    WHERE NOT tx.is_cancellation
    GROUP BY tx.customer_id
),
keyed AS (
    SELECT snap.customer_id, snap.churned, first_product.product
    FROM snap
    JOIN first_product USING (customer_id)
),
prior AS (SELECT avg(churned) AS rate FROM keyed),
stats AS (
    SELECT product, sum(churned) AS churned, count(*) AS n
    FROM keyed
    GROUP BY product
)
SELECT keyed.customer_id,
       (stats.churned + $smoothing * prior.rate) / (stats.n + $smoothing) AS first_product_churn_rate
FROM keyed
JOIN stats USING (product)
CROSS JOIN prior
ORDER BY keyed.customer_id
