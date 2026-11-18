# LinkedIn Skill Map notebooks

The project uses LinkedIn job postings to map skills that occur together and
identify job roles with similar skill profiles. The pilot uses **10,000 eligible
postings** sampled with seed **42**. The notebooks show tables and figures inline.
The terminal pipeline can also run on the full classified dataset.

## Setup

Keep the four notebooks in `notebooks/` and open the repository root in VS Code.
The notebooks read `data/processed/linkedin_jobs_classified.csv`. Preprocessing
joins job titles to skill lists by `job_link` and assigns a
`standardized_role` and a `role_family` to each classified posting.

On Windows, create the environment from the repository root and select its
Python interpreter as the notebook kernel. The supplied requirements file
targets Windows x86-64 and Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Save changes to upstream notebooks before running a downstream notebook.
Downstream notebooks read the required calculation cells from disk and run
them in memory. Each can start from a fresh kernel with the classified CSV
available. Notebooks 03 and 04 use `role_similarity.py` from
`src_big/analysis/`. Notebook 03 also uses `role_family_analysis.py`.

## Workflow

| Notebook | What it does |
| --- | --- |
| [01 · PCY exploration](01_pcy_exploration.ipynb) | Cleans and samples skill baskets, counts frequent skill pairs with PCY, and compares support thresholds and bucket counts. |
| [02 · Skill communities](02_skill_communities_louvain.ipynb) | Builds full and specialized skill graphs from frequent pairs. Uses Louvain to identify groups of skills and explores how skill groups change with resolution. |
| [03 · Job role clustering](03_job_role_clustering.ipynb) | Profiles standardized roles using the specialized skill communities. Builds a role similarity graph, applies Louvain to it, and compares roles within and across occupational families. |
| [04 · Louvain seed stability](04_louvain_seed_stability.ipynb) | Repeats Louvain on fixed skill and role graphs to measure how sensitive each partition is to the seed at several resolutions. |

### 01 and 02 · From postings to skill communities

PCY counts skill co-occurrences in two passes. Its first pass counts
individual skills and hashes pairs into buckets. The second uses those counts
to filter candidates before counting their support exactly. The pilot uses
**0.25% minimum support** (25 postings) and **250,000 buckets**. Bucket tuning
checks how many candidates reach the second pass and how this affects runtime.

In notebook 02, nodes are skills and edges connect skills that co-occur.
The graph keeps pairs with lift of at least 1.2 (PCY has already applied
minimum support), and Louvain uses the edge score as
its weight. The specialized graph excludes skills above the prevalence cutoff.
Its partition at **resolution 3.0** is used to build the role profiles.

These notebooks explore the 10,000-posting pilot with its original settings.
The full analysis uses the tuned settings: lift 1.5, maximum prevalence 15% and
skill resolution 4 (`docs/adr/0005`).

### 03 · From skill communities to job role clusters

For each role and skill community, the profile records the **share of that
role's postings mentioning at least one skill from the community**. A posting
counts once per community, even if it mentions multiple skills in that
community. Cosine similarity compares the resulting profiles.

A role enters the graph with at least **20 distinct postings** and **25%
coverage**. Coverage is the share of postings with a skill in the specialized
partition. Each eligible role selects up to **three neighbors** with cosine
similarity of at least **0.50**. An edge is retained if either role selects the
other. A second Louvain pass groups the roles using cosine similarity as the
edge weight. The selected pilot setting is **`ROLE_RESOLUTION = 1.5`**.

| Output | How to read it |
| --- | --- |
| `role_summary` | Posting counts, coverage, and which roles entered the graph. |
| `role_profiles` and `role_edges` | The skill-community prevalence of each role and the strongest retained links, with contributing skill communities and specific shared skills. |
| `role_cluster_summary` and the role graph | The size and composition of role clusters. Node colors indicate the clusters found by the second Louvain pass. |
| Family comparisons | The existing `role_family` taxonomy provides a separate comparison. Within-family heatmaps show role similarity and differences in skill-community prevalence. The macro-area heatmap compares posting-weighted family profiles. |

### 04 · Check whether the clusters persist across seeds

The notebook runs **30 seeds per resolution**. It compares **2.5, 3.0, 3.5**
for skill communities and **1.25, 1.5, 1.75** for role clusters. Within each
comparison, the graph stays fixed. The role graph is built once from the
skill partition at **resolution 3.0 and seed 42**, so variation in the role
sweep comes from the second Louvain pass.

- **ARI tables and boxplots** show how similar the partitions are across seeds.
  An Adjusted Rand Index of **1** means the same grouping, regardless of
  cluster IDs. Read the median alongside the 10th percentile and the number
  of singleton groups.
- **Co-assignment heatmaps** show how often two skills or roles land in the
  same group. A value of **0.90** means **27 out of 30 runs**.
- **Group and node tables** show which members tend to stay together and which
  vary across runs. The heatmaps are ordered using the observed run with the
  highest mean ARI to the others, called the medoid.

Use these outputs to check whether the groups you want to report persist
across seeds at the chosen resolution. The experiment measures algorithmic
stability on the pilot graphs. To check whether the conclusions transfer to
the full dataset, rebuild the graphs and repeat the comparison.

## Run the pipeline from the terminal

The [analysis guide](../src_big/analysis/README_analysis.md) documents the
script and its export options. From the repository root, pass both
resolutions explicitly to reproduce the pilot configuration.

```powershell
.\.venv\Scripts\python.exe src_big/analysis/run_analysis.py --sample-size 10000 --seed 42 --buckets 250000 --skill-resolution 3.0 --role-resolution 1.5
```

Use `--full` in place of `--sample-size 10000` to process all eligible
postings. Add `--output results/analysis/pilot_10000_res15` to export to a
new directory. Keep generated results local when committing notebook code
and documentation. Use notebook 04 for the repeated-seed experiment.
