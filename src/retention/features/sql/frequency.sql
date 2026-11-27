-- Number of distinct purchase invoices.
SELECT customer_id,
       count(DISTINCT invoice) AS frequency
FROM tx_before
WHERE NOT is_cancellation
GROUP BY customer_id
