# 0001. Build the role map from Louvain community profiles

## Context

The existing PCY pilot builds a weighted co-occurrence graph of skills. Louvain
partitions that graph. The classified postings connect the skills to
standardized job titles, making it possible to compare roles that draw on similar
skill communities. The chosen first map shows role-to-role similarity.

## Decision

Reuse the final specialized Louvain partition (pilot resolution 3.0) and the
same sampled postings. Count a posting once per community it touches, and
divide each count by all sampled postings for its standardized role. Use
cosine similarity to compare the resulting role profiles. Report the
communities with the largest contributions to each edge and the observed shared
skills, ranked by the lower of their two role-level prevalences.

For the first pilot, show roles with at least 20 distinct postings and 25%
coverage. Draw edges above or equal to 0.50, keeping the union of each role's
three strongest qualifying neighbors. A role can therefore have more than three
undirected edges. The thresholds are exploratory. The graph includes eligible
roles that have no qualifying neighbors.

## Consequences and validation

An edge summarizes similarity in community patterns. Two roles can share a
community through different skills. The scores describe the chosen sample and
partition, and title classification errors can affect the profiles.

On real data, first check coverage and role counts. Then inspect strong
same-family and cross-family links against the underlying job titles and
shared skills. Compare nearest neighbors with a cosine baseline over individual
skills from the same vocabulary, and rerun on another sample to check stability.
Before scaling, inspect the communities for non-skill terms and review
low-margin title assignments.
