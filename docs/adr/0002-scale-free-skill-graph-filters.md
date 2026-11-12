# 0002. Filter skill-graph edges by lift and support, not by count or cap

## Context

The pilot kept skill pairs with at least 25 co-occurrences and lift of at least
1.2. It then kept the 1,500 edges with the highest edge score. All three rules
depend on the number of postings. A count of 25 is 0.25% of 10,000 postings but
0.002% of the full dataset. Edge score is `log1p(pair_count) × log(lift)`, so
it also grows with the number of postings. Under these rules, a full-data run
would not be comparable to the pilot. The cap would decide which skills enter
the graph.

On the pilot, the cap only trimmed the full graph (1,853 to 1,500 edges). The
specialized graph, which feeds the role map, had 836 qualifying edges.

## Decision

Filter edges only by quantities that do not depend on sample size: PCY's
minimum support, which is a share of postings, and a minimum lift of 1.2. Drop
the edge cap and the minimum pair count. Keep edge score as the Louvain weight
only.

## Consequences

The specialized pilot graph is unchanged. The full graph keeps 353 more
low-lift edges. At full scale, the graph will contain every pair that passes
support and lift, so its size is not fixed in advance. If Louvain or plotting
becomes too slow, raise the lift threshold instead of reintroducing a cap.
