# Big dataset analysis

Run the repeatable analysis from the repository root. The input is the
classified CSV from preprocessing, with `job_link`, `standardized_role`,
`role_family`, `skills` and `similarity`. The default location is
`data/processed/linkedin_jobs_classified.csv`.

| File | Responsibility |
| --- | --- |
| `pcy.py` | Clean and sample postings, run the two PCY passes and calculate pair metrics. Removes the non-skill terms in `src_common/skill_vocabulary.py` and drops the role of postings whose title similarity is below 0.45. |
| `skill_communities.py` | Build the full and specialized skill graphs and detect their Louvain communities. |
| `role_similarity.py` | Calculate the existing role profiles and cosine similarity edges. |
| `role_clusters.py` | Group the role graph into role clusters and summarize each one. |
| `role_family_analysis.py` | Compare canonical role families and the roles within them. |
| `run_analysis.py` | Configure and run the stages, then optionally export the results. |
| `validation.py` | Check that the results hold across samples and against a skill-level baseline. |
| `community_labels.py` | Label skill communities and role clusters from their top members, using the team's names in `docs/community_names.csv` only where they still match. |
| `tuning.py` | Compare skill-graph parameter combinations on the validation samples and apply the agreed selection rule. |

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

Use `--help` to see the parameter overrides. Skill-graph edges are filtered
by PCY's minimum support (0.25%) and by `--min-lift` (1.5). Both are shares, so
they mean the same thing at any sample size (`docs/adr/0002`). There is no edge
cap. The specialized graph leaves out skills in more than 15% of postings
(`--max-prevalence`), and Louvain uses `--skill-resolution` 4. These values were
chosen by the tuning rule (`docs/adr/0005`).
`--min-title-similarity` (0.45) leaves poorly classified postings out of the
role profiles while keeping their skills (`docs/adr/0003`). Role clusters use
`--role-resolution` 1.5 by default.

## Validate before scaling

```powershell
python src_big/analysis/validation.py --sample-size 100000 --output results/analysis/validation_100000
```

This runs the pilot on three samples (seeds 42, 7 and 2024) and compares each
pair. Skill communities pass when the median ARI on shared skills is at least
**0.6**, a bar set before seeing the results. Role clusters are reported as
ARI and as the overlap of each role's three nearest neighbours. It also
compares each role's nearest neighbours under community-profile cosine with
cosine over individual skills. `skill_level_baseline.csv` lists the roles
where the two disagree most first. The project keeps community profiles and
reports this comparison as a limitation (`docs/adr/0004`).

## Tune the skill-graph parameters

```powershell
python src_big/analysis/tuning.py --output results/analysis/tuning_100000
```

This runs every combination of minimum support, minimum lift, maximum
prevalence and skill resolution on the three validation samples of 100,000
postings. For each combination it reports:

- sample and seed stability of the skill communities;
- their number and size;
- the stability of role neighbours;
- the share of neighbours in the same role family.

It then applies the selection rule written at the top of `tuning.py`. Results
are appended one combination at a time, so rerunning the same command after an
interruption resumes.

## Outputs

Omit `--output` for a console summary. With `--output`, supply a new
directory for the CSV tables, GEXF graphs and `run.json` manifest. The
manifest records the sample, cutoffs and seeds. `skill_prevalence.csv.gz`
lists every skill seen in the data and is compressed to stay under GitHub's
file size limit; `pd.read_csv` reads it directly.

Louvain numbers communities differently in every run, so never name a group by
its number. `community_labels.csv` labels each group from its top members. To
give a group a name, copy its `kind` and `top_members` into
`docs/community_names.csv` and add a `name`. The name is used only while the
group keeps the same top members, and a warning lists names that no longer
match. Notebooks read labels with `community_labels.load_labels(results_dir)`.

Add
`--family "data & analytics"` to include that family's comparison tables and
figure. Choose a different output directory for each run.

The notebooks in `notebooks/` are the exploratory entry points. They display
results inline. The terminal command imports Python modules directly.
