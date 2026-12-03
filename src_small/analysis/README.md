# Small dataset analysis

The small dataset is a separate set of about 124,000 LinkedIn postings from
Kaggle (the *arshkon* dataset, after its author). Almost all are from the US
and about 29% have a salary. The main dataset has no salaries. The project
uses the small dataset only to attach salaries to the standardized roles of the
main analysis.

Download `postings.csv` from <https://www.kaggle.com/datasets/arshkon/linkedin-job-postings/data>,
and rename it to `data/raw/small_dataset.csv`. It is excluded from git like the
other raw data.

## Salaries

```powershell
python src_small/analysis/salary.py --results results/analysis/full
```

`salary.py` does the following:

1. Keeps postings with a positive normalized salary within two standard
   deviations of the mean on a log scale. This keeps 35,556 of 36,059
   postings with a salary. Most removed salaries are pay-period errors.
   Volunteer postings and empty titles are then dropped, as in the main dataset.
2. Cleans and classifies the titles with `src_common/title_classification.py`,
   the same title cleaning, taxonomy, model (JobBERT) and 0.45 similarity
   threshold as the main dataset. A title therefore gets the same role in both
   datasets.
3. Writes three tables to `results/salary/`:
   - `role_salary.csv`: median and quartiles per role. Roles with fewer than 10
     salary postings are marked as not reliable.
   - `role_cluster_salary.csv`: median of the reliable role medians in each
     role cluster, so every role counts once.
   - `skill_community_salary.csv`: mean role median, weighted by how often each
     role asks for the community.

The last two depend on the analysis parameters, so rerun the script after every
full analysis run. Title classification is cached in
`data/processed/small_dataset_title_mapping.csv`.

`src_small/visualization/salary_visualization.ipynb` draws the figures and the
Career Compass from these tables.

Limitations:

- Salaries are US salaries, while the main dataset also covers the UK, Canada
  and Australia.
- Only about 29% of postings have a salary. They are concentrated in states
  where publishing pay is required.
- The two datasets cover slightly different periods.
- Weighted salaries are associations between roles, not the effect of a skill
  on pay.

## Exploratory work not used in the results

These notebooks are kept as a record of an earlier approach. They are not part
of the results and will not run as they are. They read `datasets/` and
`models/` folders that are not in the repository, and the results of an earlier
pilot (`job_community_membership.csv`).

| Notebook | What it did |
| --- | --- |
| `cleaning_small.ipynb` | Salary cleaning. Its rules are reused in `salary.py`. |
| `nlp_topics_small.ipynb` | Grouped job descriptions into topics with BERTopic (MiniLM embeddings). |
| `vector_mapping_job_communities.ipynb` | Matched titles to roles with MiniLM at similarity 0.7, and matched each role to its nearest BERTopic cluster. |
| `vector_mapping_skill_communities.ipynb` | Matched each skill community, written as a string of its skills, to its nearest BERTopic cluster. |

Why they were left out:

- **BERTopic clusters were too coarse.** 12,542 of 35,555 postings (35%) fell
  outside any cluster, and the model produced 273 clusters, many of them
  subsets of others.
- **Role to cluster matching was weak.** 40 of 233 roles had a best similarity
  below 0.45, and a role's salary came from a broad cluster rather than from
  postings for that role.
- **Skill community to cluster matching was weak.** Similarities were 0.6 to
  0.7, and several skill communities matched the same cluster, so they received
  the same salary.
- **Title matching used a different classifier.** MiniLM at threshold 0.7
  matched 51% of postings, while the main dataset uses JobBERT at 0.45. The
  same title could get different roles in the two datasets. `salary.py`
  replaces it with the main dataset's classifier.

`outputs/` holds the pages and role salaries produced by this earlier approach.
