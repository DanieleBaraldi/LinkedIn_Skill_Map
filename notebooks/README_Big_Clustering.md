# LinkedIn Skill Map notebooks

The notebooks explore how skills co-occur in LinkedIn postings and how those
patterns connect standardized job roles. The pilot uses **10,000 eligible
postings** sampled with seed **42**. Tables and figures are displayed inline.

## Setup and execution

Keep all three notebooks in `notebooks/`. The input is
`data/processed/linkedin_jobs_classified.csv`, produced by the classification
pipeline. The analysis uses `job_link`, `standardized_role`, `role_family`, and
the cleaned skill baskets derived from `skills`.

On Windows, run these commands from the repository root and select the
`.venv` Python interpreter as the notebook kernel in VS Code. The supplied
requirements file targets Windows x86-64 and Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| Notebook | What to inspect |
| --- | --- |
| [01 · PCY exploration](01_pcy_exploration.ipynb) | Clean and sample posting skill baskets, find frequent skill pairs, and explore support, lift and the effect of changing PCY settings. |
| [02 · Skill communities](02_skill_communities_louvain.ipynb) | Build the full and specialized skill graphs, compare Louvain resolutions, and inspect the skills in each community. |
| [03 · Job role clustering](03_job_role_clustering.ipynb) | Build role profiles from the specialized skill communities, cluster the role similarity graph, and compare roles within and across occupational families. |

Read the notebooks in order. Each downstream notebook recomputes its required
upstream cells in memory from the classified input. Save upstream changes
before running a downstream notebook, since it reads those cells from disk.
Notebook 03 imports `role_similarity.py` and `role_family_analysis.py` from
`src_big/analysis/`.

## Pilot configuration

| Stage | Setting |
| --- | --- |
| PCY | Minimum support **0.25%**, equivalent to 25 postings in the 10,000-posting pilot. |
| Louvain on skills | Resolution **3.0** for the specialized partition used to build role profiles. |
| Role graph | At least **20 distinct postings** and **25% coverage** per role. Each eligible role selects up to **three neighbors** with cosine similarity of at least **0.50**. An undirected edge is retained if either role selects the other. |
| Louvain on roles | Resolution **1.5** is the selected pilot setting after exploratory comparison. Set `ROLE_RESOLUTION = 1.5` in notebook 03. |

The two Louvain resolutions apply to different graphs. Role resolution controls
how the existing role graph is partitioned. Treat **1.5** as the pilot
reference and revisit it when changing the sample or graph construction.

## Reading the role results

- **`role_summary`** reports posting counts, coverage and graph eligibility.
  Coverage is the share of a role's postings with at least one skill in the
  specialized partition.
- **`role_profiles` and `role_edges`** explain why roles are connected. Each
  profile value is the share of that role's postings mentioning at least one
  skill in a given community. The edge table reports cosine similarity,
  the skill communities contributing most and specific shared skills.
- **`job_community_summary`** describes the clusters of roles, including group
  size, central roles and shared skills found on internal edges. In the role
  network, node colors identify these clusters.
- **Family comparisons** use `role_family`, the existing occupational taxonomy.
  The within-family heatmaps compare individual roles and show differences in
  skill-community prevalence in percentage points. The macro-area similarity
  heatmap compares posting-weighted family profiles across all eligible
  families. These are descriptive comparisons for the pilot.

## Reproduce the pilot from the terminal

For a scripted run, use [the analysis command](../src_big/analysis/README_analysis.md)
from the repository root. Pass the role resolution explicitly to reproduce
the selected notebook setting.

```powershell
.\.venv\Scripts\python.exe src_big/analysis/run_analysis.py --sample-size 10000 --seed 42 --skill-resolution 3.0 --role-resolution 1.5
```

Add `--output results/analysis/pilot_10000_res15` to export results to a new
directory. Keep generated analysis files local when committing notebook code
and documentation.
