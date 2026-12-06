-- (d) A bad join: a lookup table that repeats the key of a share $share of customers.
-- Joining features to it duplicates those customers' rows.
SELECT customer_id FROM noise
UNION ALL
SELECT customer_id FROM noise WHERE u < $share
ORDER BY customer_id
