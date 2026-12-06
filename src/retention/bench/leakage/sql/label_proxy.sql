-- (a) Label proxy with an innocent name. A lookup table keyed by customer, with no time
-- dimension, holds a column whose correlation with the label is $rho:
--   engagement_score = rho * standardised(label) + sqrt(1 - rho^2) * N(0, 1)
WITH s AS (SELECT avg(churned) AS mean, stddev_pop(churned) AS sd FROM snap)
SELECT snap.customer_id,
       $rho * (snap.churned - s.mean) / s.sd + sqrt(1 - $rho * $rho) * noise.z AS engagement_score
FROM snap
JOIN noise USING (customer_id)
CROSS JOIN s
ORDER BY snap.customer_id
