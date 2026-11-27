# 0007 · Segmentation rules

**Status:** accepted · November 2026

1. **Log-scale recency, frequency and spend before standardising.** Raw spend is so skewed that
   K-means spent clusters on a handful of big buyers (segments of 4 and 36 customers).
2. **Choose k by silhouette among admissible solutions:** mean bootstrap adjusted Rand index
   ≥ 0.7 over 20 refits *and* every segment ≥ 2% of customers. ARI alone does not catch outlier
   clusters; the original method scores 0.92 despite its 4-customer segment.
3. **k ≥ 3.** Silhouette favours k = 2, which only splits active from lapsed and cannot separate
   new customers from lapsing ones. The floor is an actionability choice, stated in config.
4. **Names come from the data.** Each segment's median recency and frequency, relative to
   population terciles, picks an archetype; spend disambiguates repeats. No hand-written names.
5. **Validate segments on the future.** Segments are built at a cutoff, and each one's real churn
   in the following 90 days is reported beside it.
