# PCY Skill Analysis Exploration — README

## Purpose

This notebook explores whether the **PCY frequent-itemset algorithm** can be used to build an interpretable map of skill relationships from LinkedIn job postings.

The analysis is currently performed on a reproducible **10,000-job pilot sample** before scaling to the complete dataset.

Each job posting is represented as a basket:

```text
job posting = basket
skill       = item
```

PCY is then used to identify skill pairs that co-occur frequently across job postings.

---

## Input data

The notebook uses the classified dataset produced by the pre-processing pipeline:

```text
datasets/linkedin_jobs_classified.csv
```

Relevant columns include:

```text
job_link
skills
n_skills
job_title
standardized_role
role_family
```

The standardized occupation variables are preserved for later role-level analyses, although the current PCY pilot focuses first on the **global skill network**.

---

## 1. Parsing skill baskets

Because Python lists are stored as strings when the dataset is exported to CSV, the `skills` column is parsed back into Python lists.

The original skill column is preserved.

A separate column:

```text
skills_pcy
```

is created specifically for the PCY experiment.

Duplicates within each basket are removed before pair generation.

---

## 2. Additional PCY-specific cleaning

The first PCY pilot revealed several statistically strong relationships that were not useful for a skill map.

Examples included:

```text
dental benefits <-> vision benefits
bending <-> stooping
standing <-> walking
```

These are benefits or physical job requirements rather than competencies.

They are therefore removed from `skills_pcy`.

Examples of newly excluded terms include:

```text
dental benefits
vision benefits
medical benefits
medical insurance
vision insurance
bending
stooping
standing
walking
reaching
lifting
climbing
```

Ambiguous terms such as:

```text
medical
dental
assessment
evaluation
empathy
diversity
inclusion
```

are intentionally retained until there is stronger evidence that they should be removed.

This cleaning strategy is data-driven: high-lift pairs are also used as diagnostics for residual contamination.

---

## 3. Reproducible pilot sample

The current experiment uses:

```python
SAMPLE_SIZE = 10_000
RANDOM_STATE = 42
```

The sample is random rather than stratified.

This is important because support should approximate the overall frequency of a skill or pair in the job market.

The fixed random seed makes comparisons between methodological changes reproducible.

---

## 4. Integer encoding

Skill names are mapped to integer IDs before PCY is executed.

Example:

```text
python  -> 125
sql     -> 812
tableau -> 941
```

Working with integer IDs makes pair generation and hashing more efficient.

---

## 5. Deterministic pair hashing

A custom deterministic hash function is used instead of Python's built-in `hash()`.

This guarantees that the same skill pair is mapped to the same bucket across different sessions.

---

# PCY algorithm

## 6. Pass 1

PCY Pass 1 performs two tasks simultaneously:

1. counts how often every individual skill occurs;
2. generates every pair in every basket and increments only the corresponding hash-bucket count.

The individual pair counts are **not stored** during Pass 1.

The result is:

```text
singleton_counts
bucket_counts
```

---

## 7. Pass 2

A skill pair is counted explicitly only when:

1. both skills are frequent singletons;
2. the pair hashes to a frequent bucket.

The final pair count is then compared with the support threshold.

The main benefit is that many impossible or unlikely candidate pairs can be discarded before storing their counts.

---

# Parameter tuning

## 8. Minimum support

Four support thresholds were tested on the 10,000-job sample:

| Minimum support | Minimum jobs |
| ---: | ---: |
| 0.10% | 10 |
| 0.25% | 25 |
| 0.50% | 50 |
| 1.00% | 100 |

The first pilot showed the following pattern:

- **0.10%** retained too many skills and buckets, providing very weak PCY filtering.
- **0.50%** and **1.00%** were computationally efficient but increasingly restrictive.
- **0.25%** retained enough structure for a meaningful skill network while still allowing effective filtering.

The current working value is therefore:

```python
CHOSEN_SUPPORT = 0.0025
```

which means that a pair must appear in at least **25 of the 10,000 sampled jobs**.

This is a pilot choice and will need to be reconsidered when the analysis is scaled to the complete dataset.

---

## 9. Hash-bucket tuning

Keeping support fixed at 0.25%, four bucket configurations were tested.

The first pilot produced approximately:

| Buckets | Frequent bucket share | Candidate pairs | Frequent pairs | Bucket reduction |
| ---: | ---: | ---: | ---: | ---: |
| 50,000 | 97.64% | 88,120 | 2,229 | 0.31% |
| 100,000 | 21.36% | 33,029 | 2,229 | 27.37% |
| 250,000 | 1.66% | 5,809 | 2,229 | 54.06% |
| 500,000 | 0.59% | 3,558 | 2,229 | 59.28% |

The key result is that all configurations returned the same:

```text
2,229 frequent pairs
```

Changing the number of buckets therefore affected computational filtering but not the true frequent-pair output.

The current working choice is:

```python
CHOSEN_BUCKETS = 250_000
```

because it provided a strong reduction in candidate pairs while the additional benefit of doubling to 500,000 buckets was comparatively small.

---

## 10. PCY diagnostic variables

The tuning tables use the following quantities.

### `min_support`

Minimum proportion of job postings in which an item/pair must occur.

### `min_count`

Absolute frequency corresponding to the support threshold.

### `frequent_skills`

Number of individual skills occurring at least `min_count` times.

### `frequent_bucket_pct`

Share of hash buckets whose count reaches the support threshold.

Lower values indicate stronger PCY filtering.

### `candidate_pairs`

Distinct skill pairs that survive the singleton and bucket filters and are explicitly counted.

### `frequent_pairs`

Candidate pairs whose true observed frequency reaches `min_count`.

### `bucket_reduction_pct`

Share of pair occurrences prevented from reaching the explicit pair counter by the bucket filter.

### `pass2_seconds`

Runtime of PCY Pass 2.

---

# Pair-level interpretation

## 11. Support

For skills \(A\) and \(B\):

\[
Support(A,B)
=
\frac{\#Jobs(A \cap B)}{N}
\]

Support measures how common the pair is in the overall sample.

---

## 12. Confidence

\[
Confidence(A \rightarrow B)
=
P(B|A)
\]

It measures how often skill \(B\) occurs among jobs that require \(A\).

Confidence is directional:

```text
A -> B
```

can differ from:

```text
B -> A
```

---

## 13. Lift

\[
Lift(A,B)
=
\frac{P(A,B)}
{P(A)P(B)}
\]

Interpretation:

```text
lift = 1  -> association expected under independence
lift > 1  -> skills co-occur more often than expected
```

Lift is particularly useful because raw frequency alone is dominated by common skills such as communication or teamwork.

Very high lift is also used as a data-quality diagnostic.

---

## 14. Jaccard similarity

\[
J(A,B)
=
\frac{|Jobs_A \cap Jobs_B|}
{|Jobs_A \cup Jobs_B|}
\]

Jaccard measures how strongly the two sets of job postings overlap.

---

## 15. Exploratory edge score

For graph ranking, an additional heuristic is currently used:

\[
edge\_score
=
\log(1+pair\_count)
\times
\log(lift)
\]

This score rewards edges that are both:

- reasonably frequent;
- more strongly associated than expected under independence.

`edge_score` is **not part of PCY**. It is only an exploratory graph-ranking measure.

---

# Skill prevalence

For each skill:

\[
prevalence(skill)
=
\frac{\#Jobs\ containing\ skill}{N}
\]

The first pilot identified only a small number of skills above 10% prevalence.

Examples included:

```text
communication
problem solving
customer service
teamwork
leadership
microsoft office
time management
attention to detail
```

These are legitimate broad skills and remain in the PCY results.

---

# Skill-network construction

## 16. Full Skill Map

The Full Map preserves both specialized and generic skills.

Current exploratory graph filters are:

```python
min_lift = 1.2
min_pair_count = 25
max_edges = 1500
```

In the first pilot the graph contained approximately:

```text
360 nodes
1,500 displayed edges
```

The edge count reached the configured display cap.

---

## 17. Specialized Skill Map

The Specialized Map is intended to make occupational ecosystems easier to interpret.

Skills with prevalence above:

```python
MAX_PREVALENCE = 0.10
```

are excluded **only from this graph representation**.

They are not deleted from the PCY results.

In the first pilot the specialized graph contained approximately:

```text
277 nodes
880 edges
```

The purpose is to reduce the dominance of broad skills such as communication, teamwork and problem solving.

---

# Community detection

## 18. Louvain

The skill network is partitioned using Louvain community detection.

The current exploratory configuration is:

```python
weight = "edge_score"
resolution = 1.0
```

The resulting communities are inspected through their most prevalent skills.

The goal is to determine whether the network naturally produces coherent skill ecosystems such as:

```text
Data / AI
BI / Analytics
Cloud / DevOps
Healthcare
Finance / Accounting
Sales / Retail
Engineering / Manufacturing
```

These labels are not imposed in advance.

The actual communities must be interpreted from the skills contained in each detected cluster.

`resolution = 1.0` is still a default exploratory value and has **not yet been tuned**.

---

# Visualization

The notebook currently provides a simple exploratory network visualization.

To avoid an unreadable graph:

- only the most central nodes are plotted;
- only a limited number of labels are shown;
- node size reflects skill prevalence/frequency;
- node grouping can reflect detected communities.

The final visualization strategy has not yet been selected.

Possible future outputs include:

- a global skill-network overview;
- a specialized skill map;
- community-level maps;
- local ego networks for individual skills.

---

# Local skill inspection

A helper function allows the neighborhood of a selected skill to be inspected directly.

For example:

```python
inspect_skill("python", pair_df)
```

returns related skills together with pair frequency, support, lift and Jaccard similarity.

This is often more interpretable than the complete global graph.

---

# Current working configuration

The pilot currently uses:

```text
Sample size:                10,000 jobs
Random seed:                42
Minimum support:            0.25%
Minimum pair count:         25 jobs
Number of PCY buckets:      250,000

Specialized-map threshold:  10% prevalence
Graph minimum lift:         1.2
Graph minimum pair count:   25
Maximum displayed edges:    1,500

Louvain resolution:         1.0
```

The first two PCY parameters are the current working choices from the pilot.

The graph filters and Louvain resolution remain exploratory.

---

# Relationship with standardized job roles

The current PCY pilot constructs a **global skill map** without conditioning on occupation.

The standardized roles created during pre-processing will become important in the next analytical layer.

The planned structure is:

```text
Global skill co-occurrence network
            |
            v
Role × Skill profiles
            |
            v
Similarity between standardized occupations
            |
            v
Compare skill-similar roles using job availability
and applicant competition
```

For each standardized occupation, the project can estimate:

\[
P(skill | role)
\]

This will allow occupations with similar skill requirements to be identified and later compared using applicant and vacancy information.

---

# Current methodological status

The PCY pilot has successfully established:

- a reproducible basket representation;
- a working two-pass PCY implementation;
- support-threshold diagnostics;
- bucket-count diagnostics;
- interpretable frequent-pair metrics;
- global and specialized skill-network representations;
- an initial Louvain community-detection workflow.

The main immediate task is to rerun the pilot after the updated non-skill cleaning and verify that high-lift relationships are now dominated by genuine competencies rather than benefits or physical job requirements.

If the resulting communities are qualitatively coherent, the next steps are:

1. tune community resolution and visualization;
2. validate the methodology on the pilot;
3. scale PCY to the complete LinkedIn dataset;
4. construct role-level skill profiles using `standardized_role`.
