# Registered hypotheses

Registered before any benchmark or experiment execution. Each run records the
Git commit containing this file and its source-code revision.

## Part 3: GloVe query difficulty

At fixed search effort, queries with lower relative contrast will have lower
recall. Their nearest neighbours are less separated from ordinary vectors, so
graph traversal or coarse quantization is more likely to miss them. Contrast is
mean Euclidean distance to a seeded 4,096-vector sample divided by exact nearest
distance, minus one. Tuning-query quartiles define the final-query bins. The
prediction concerns all three indexes; report exceptions rather than changing
the definition after seeing results.

## Part 4: Cluster imbalance

Increasing the occupancy ratio of one Gaussian cluster from 1 to 4, 16, and 64
will harm IVF-Flat's recall/speed trade-off more than HNSW's. With uniformly
distributed queries over clusters, coarse partitions trained on imbalanced data
may allocate effort poorly to minority clusters. Hold count, dimension,
centroids, spread and queries fixed. Freeze search effort selected for recall
0.95 on control tuning queries. Rebuild indexes and exact references for each
condition. A failure to observe the predicted difference is a valid result.
