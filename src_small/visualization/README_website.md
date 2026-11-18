# Website (skill_map.html)

`build_website.py` builds `skill_map.html` from the pipeline outputs. All numbers and texts on the page
(findings, captions, method steps, limitations) are computed from the data, so re-running it after a new
analysis updates the whole page. The result is a single HTML file with the data embedded; it opens offline
and can be published with GitHub Pages.

## Run

From the repository root:

```bash
python src_small/visualization/build_website.py \
  --results results/analysis/processed_analysis/<run_folder> \
  --role-salary <role salary csv from src_small/analysis/salary.py> \
  --community-salary <community salary csv>     # optional
  --tuning src_small/analysis/processed_analysis  # optional
  --raw-postings data/raw/postings.csv          # optional
  --names src_small/visualization/community_names.json  # optional
```

Output: `src_small/visualization/skill_map.html` (change with `--out`).
Needs `pandas`, `numpy` and `networkx` (3.4+ for ForceAtlas2; older versions fall back to a spring layout).

## Inputs

| Argument | Required | What it needs |
|---|---|---|
| `--results` | yes | `run.json`, `skill_communities_specialized.csv`, `skill_edges_specialized.csv`, `skill_prevalence.csv`, `frequent_skill_pairs.csv`, `job_community_membership.csv`, `role_similarity_edges.csv`, `role_map_diagnostics.csv`, `role_community_profiles.csv` |
| `--role-salary` | yes | one row per role. Column names are detected: role (`role` / `standardized_role` / `matched_role`), count (`postings` / `n_postings` / `n` / `count`), median (`median_salary` / `median`) |
| `--community-salary` | no | `community, postings, median_salary, p25_salary, p75_salary` and optionally `cluster_based_median` (second method). Without it, the community medians are computed from the role medians weighted by postings, and the "two methods" chart is hidden |
| `--tuning` | no | `PCY_support_tuning*.csv` and `PCY_bucket_tuning*.csv`; without them the tuning charts are hidden |
| `--raw-postings` | no | raw arshkon `postings.csv` (`normalized_salary`, `pay_period`) for the salary cleaning chart |
| `--names` | no | community names, see below |

Other options: `--title-threshold` (default 0.45, only used in the method text), `--min-salary-postings`
(default 10: roles with fewer matched postings get no salary).

## Community names

Community IDs change with every run, so names are not hard-coded. Without `--names`, each community is named
after its two most common skills or roles, and the script prints the top skills/roles of every community.
Use that list to write a JSON file:

```json
{
  "skill": {"0": "Healthcare & nursing", "1": "Software & data"},
  "job":   {"0": "Engineering & construction"}
}
```

Communities missing from the file keep the automatic name.
`community_names_pilot25000.json` holds the names we used for the 25,000-posting pilot (only valid for that run).
