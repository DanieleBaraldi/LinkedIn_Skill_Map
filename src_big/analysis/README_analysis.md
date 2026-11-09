# Big dataset analysis

Run the repeatable analysis from the repository root. The input is the
classified CSV from preprocessing, with `job_link`, `standardized_role`,
`role_family` and `skills`. The default location is
`data/processed/linkedin_jobs_classified.csv`.

| File | Responsibility |
| --- | --- |
| `pcy.py` | Clean and sample postings, run the two PCY passes and calculate pair metrics. |
| `skill_communities.py` | Build the full and specialized skill graphs and detect their Louvain communities. |
| `role_similarity.py` | Calculate the existing role profiles and cosine similarity edges. |
| `job_communities.py` | Cluster the role graph and summarize each community. |
| `role_family_analysis.py` | Compare canonical role families and the roles within them. |
| `run_analysis.py` | Configure and run the stages, then optionally export the results. |

Use the Python environment from the notebooks. The core command uses NumPy,
pandas and NetworkX with Louvain support. The optional family analysis also
uses Matplotlib.

## Run the analysis

The pilot defaults to 10,000 eligible postings and seed 42.

```powershell
python src_big/analysis/run_analysis.py --output results/analysis/pilot_10000
python src_big/analysis/run_analysis.py --sample-size 25000 --output results/analysis/pilot_25000
python src_big/analysis/run_analysis.py --full --output results/analysis/full
```

`--full` keeps all postings with a nonempty cleaned skill basket. It is
independent of the *full skill graph*, which includes generic skills and is
computed alongside the specialized graph. The role stage uses the specialized
partition. The full dataset uses the same in-memory algorithm, so runtime and
memory depend on the number and length of the skill baskets.

Use `--stage pcy` or `--stage skills` to stop after an earlier stage. For
example, inspect the skill graph on the full input before computing role
profiles:

```powershell
python src_big/analysis/run_analysis.py --full --stage skills
```

Use `--help` to see the parameter overrides. The graph edge cap is 1,500 by
default, including with `--full`. Use `--max-edges 0` for all qualifying
edges. The PCY minimum count scales with the number of input postings through
the support fraction. The skill-graph minimum count and role eligibility
thresholds are separate parameters.

## Outputs

Omit `--output` for a console summary. With `--output`, supply a new
directory for the CSV tables, GEXF graphs and `run.json` manifest. The
manifest records the sample, cutoffs and seeds. Add
`--family "data & analytics"` to include that family's comparison tables and
figure. Choose a different output directory for each run.

The notebooks in `notebooks/` are the exploratory entry points. They display
results inline. The terminal command imports Python modules directly.
