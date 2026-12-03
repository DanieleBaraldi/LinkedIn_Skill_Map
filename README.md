# LinkedIn Skill Map

This project maps what the job market asks for and how close different jobs are, using about 1.25
million LinkedIn job postings from January 2024 (US, UK, Canada and Australia).

1. Each posting's skill list is treated as a basket. **PCY** finds the skills that are frequently
   asked for together.
2. **Louvain** groups the skill network into **skill communities**.
3. Each job title is mapped to one of 291 standardized roles. Each role gets a profile: the share of
   its postings that ask for each skill community.
4. Roles are compared by the cosine similarity of their profiles, and grouped into **role clusters**.
5. Salaries from a second, smaller LinkedIn dataset are attached to the roles.

Results are published as an interactive website (`src_small/visualization/skill_map.html`) and in
the project report. Terms are defined in `docs/GLOSSARY.md`, and the main decisions are recorded in
`docs/adr/`.

## 1. Data

The data is not in the repository. Download it from Kaggle and put it in `data/raw/`:

| Dataset | Link | Files to place in `data/raw/` |
| --- | --- | --- |
| Main dataset (1.3M postings with skills) | <https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024> | `job_skills.csv`, `linkedin_job_postings.csv` (`job_summary.csv` is not needed) |
| Small dataset (124k postings, with salaries) | <https://www.kaggle.com/datasets/arshkon/linkedin-job-postings/data> | `postings.csv`, **renamed to `small_dataset.csv`** |

`data/` is excluded from git, except `data/sample/`, which holds small tuning tables used by the
figures.

## 2. Setup

Python 3.13:

```bash
pip install -r requirements.txt
```

Title classification runs the JobBERT model (`TechWolf/JobBERT-v2`), which is downloaded the first
time it is used. On a CPU it takes 1–2 hours. A GPU is used automatically when available.

## 3. Run the project

Run from the repository root, in this order. Every step reads the outputs of the previous ones.

| Step | Command | Output |
| --- | --- | --- |
| 1. Clean the data and classify job titles | Run `src_big/preprocessing/LinkedIn_job_classification_pipeline.ipynb` top to bottom | `data/processed/linkedin_jobs_classified.csv`, `data/processed/job_title_mapping.csv` |
| 2. PCY, skill communities, role map and role clusters | `python src_big/analysis/run_analysis.py --full --output results/analysis/full` | `results/analysis/full/` |
| 3. Salaries from the small dataset | `python src_small/analysis/salary.py` | `results/salary/` |
| 4. Figures and interactive network pages | Run `src_big/visualization/PCY_visualization.ipynb` and `src_small/visualization/salary_visualization.ipynb` | Figures in the notebooks; `.html` and `.gexf` files next to them |
| 5. Website | See `src_small/visualization/README_website.md` | `src_small/visualization/skill_map.html` |

`run_analysis.py` refuses to overwrite an existing output folder, so delete or rename
`results/analysis/full` before running it again. Its defaults are the tuned parameters
(`docs/adr/0005`).

The checks behind the parameter choices can be rerun separately:

- `python src_big/analysis/validation.py --sample-size 100000 --output results/analysis/validation_100000`
  checks stability across samples.
- `python src_big/analysis/tuning.py --output results/analysis/tuning_100000` compares parameter
  combinations.

Skill communities and role clusters are named in `docs/community_names.csv`. Louvain renumbers groups
on every run, so a name is matched by the group's top members, never by its number. See
`src_big/analysis/README_analysis.md`.

## 4. Project structure

```text
LinkedIn_Skill_Map/
├── README.md                    this file
├── requirements.txt             Python packages and versions
├── data/                        (not in git) raw Kaggle files and processed datasets
│   ├── raw/                     job_skills.csv, linkedin_job_postings.csv, small_dataset.csv
│   ├── processed/               classified postings and title mappings, written by steps 1 and 3
│   └── sample/                  PCY tuning tables from the 10k pilot (in git)
├── docs/
│   ├── GLOSSARY.md              project terms (skill community, role cluster, ...)
│   ├── adr/                     decision records 0001–0005
│   └── community_names.csv      names of skill communities and role clusters
├── src_common/                  code shared by both datasets
│   ├── skill_vocabulary.py      terms that are not skills (benefits, degrees, occupations)
│   └── title_classification.py  title cleaning, the 291-role taxonomy and the JobBERT classifier
├── src_big/                     main dataset
│   ├── preprocessing/           step 1: classification notebook and its README; initial data exploration
│   ├── analysis/                step 2: the analysis modules (below) and README_analysis.md
│   └── visualization/           step 4: PCY_visualization.ipynb, skill and role network pages
├── src_small/                   small dataset
│   ├── preprocessing/           exploration of the small dataset
│   ├── analysis/                step 3: salary.py; earlier BERTopic notebooks kept as exploration
│   └── visualization/           steps 4–5: salary notebook, Career Compass, website builder
├── notebooks/                   exploratory notebooks on the 10k pilot (PCY, Louvain, roles, seed stability)
└── results/
    ├── analysis/full/           final results on all postings (tables, graphs, group labels)
    ├── analysis/validation_*/   stability checks on 50k and 100k samples
    ├── analysis/tuning_100000/  measures of every parameter combination, and the selection
    └── salary/                  salaries per role, role cluster and skill community
```

Modules in `src_big/analysis/`:

| File | What it does |
| --- | --- |
| `pcy.py` | Loads the classified postings, removes non-skills and runs the two PCY passes. |
| `skill_communities.py` | Builds the skill graph (filtered by lift and prevalence) and finds Louvain communities. |
| `role_similarity.py` | Builds role profiles and the cosine similarity links between roles. |
| `role_clusters.py` | Groups the role graph into role clusters with Louvain. |
| `community_labels.py` | Names skill communities and role clusters, using `docs/community_names.csv`. |
| `role_family_analysis.py` | Optional: compares one taxonomy family's roles with other families. |
| `run_analysis.py` | Runs all of the above from the command line and saves the results. |
| `validation.py` | Checks stability across samples and compares with skill-level similarity. |
| `tuning.py` | Tests parameter combinations and applies the selection rule. |

## 5. Main outputs

In `results/analysis/full/`:

| File | Content |
| --- | --- |
| `frequent_skill_pairs.csv` | PCY frequent pairs with support, confidence, lift and edge score. |
| `skill_communities_specialized.csv` | Each skill and its community, as used by the role map. |
| `role_map_diagnostics.csv` | Postings and skill coverage per role. |
| `role_community_profiles.csv` | Role profiles: share of postings per skill community. |
| `role_similarity_edges.csv` | Links between similar roles, with the skills they share. |
| `role_cluster_membership.csv` | Each role and its role cluster. |
| `role_cluster_summary.csv` | One summary per role cluster. |
| `community_labels.csv` | Names of all skill communities and role clusters. |
| `*.gexf` | Skill and role graphs, which open in Gephi. |
| `run.json` | Settings and counts of the run. |

`results/salary/` holds `role_salary.csv`, `role_cluster_salary.csv` and
`skill_community_salary.csv`.

## 6. Limitations

- **A one-week snapshot.** The postings cover one week, so the project describes the market at one
  point in time, not trends.
- **Role neighbours are indicative.** About half of a role's three nearest roles change between
  samples, and role clusters are less stable (`docs/adr/0004`).
- **Salaries are less representative.** They come from a different dataset: almost only US postings,
  and only the 29% that publish pay.
- **Titles are classified automatically.** Postings whose title matches its role with similarity
  below 0.45 (about 8%) are left out of role profiles (`docs/adr/0003`).
