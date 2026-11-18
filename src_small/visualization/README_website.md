# Website (skill_map.html)

`build_website.py` builds `skill_map.html` from the pipeline outputs. All numbers and texts on the page
(findings, captions, method steps, limitations) are computed from the data, so re-running it after a new
analysis updates the whole page. The result is a single HTML file with the data embedded; it opens offline
and can be published with GitHub Pages.

## Run

From the repository root, after `src_big/analysis/run_analysis.py` and `src_small/analysis/salary.py`:

```bash
python src_small/visualization/build_website.py \
  --results results/analysis/full \
  --role-salary results/salary/role_salary.csv \
  --community-salary results/salary/role_cluster_salary.csv \
  --tuning data/sample \
  --raw-postings data/raw/small_dataset.csv
```

Output: `src_small/visualization/skill_map.html` (change with `--out`).
Needs `pandas`, `numpy` and `networkx` (3.4+ for ForceAtlas2; older versions fall back to a spring layout).

## Inputs

| Argument | Required | What it needs |
|---|---|---|
| `--results` | yes | `run.json`, `skill_communities_specialized.csv`, `skill_edges_specialized.csv`, `skill_prevalence.csv.gz`, `frequent_skill_pairs.csv`, `role_cluster_membership.csv`, `role_similarity_edges.csv`, `role_map_diagnostics.csv`, `role_community_profiles.csv` |
| `--role-salary` | yes | one row per role. Column names are detected: role (`role` / `standardized_role` / `matched_role`), count (`postings` / `n_postings` / `n` / `count`), median (`median_salary` / `median`) |
| `--community-salary` | no | `role_cluster_salary.csv` from `salary.py`: the median of the role medians per role cluster and their quartiles. Without it, cluster medians are computed from the role medians weighted by postings |
| `--tuning` | no | `PCY_support_tuning*.csv` and `PCY_bucket_tuning*.csv` (in `data/sample`); without them the tuning charts are hidden |
| `--raw-postings` | no | the small dataset (`normalized_salary`, `pay_period`) for the salary cleaning chart |

Other options: `--title-threshold` (default 0.45, only used in the method text), `--min-salary-postings`
(default 10: roles with fewer matched postings get no salary).

## Group names

Louvain renumbers skill communities and role clusters on every run, so names are never tied to a number.
Each group is labelled by `src_big/analysis/community_labels.py`: from its two most common skills or roles,
or with a name the team wrote in `docs/community_names.csv`, used only while the group keeps the same top
members. To name a group, copy its `kind` and `top_members` from `results/analysis/full/community_labels.csv`
into `docs/community_names.csv` and add a `name`, then rebuild the page.
