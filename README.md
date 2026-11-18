# LinkedIn_Skill_Map
This project analyzes large-scale LinkedIn job posting data to map skill relationships and identify career opportunities across occupations

> **Status.** `results/analysis/full` and `results/salary` come from the full dataset with the tuned skill-graph parameters (`docs/adr/0005`), and the notebooks in `src_big/visualization` and `src_small/visualization` have been re-run on them. The figures and tables are current. The written commentary in those notebooks still describes the earlier pilot and needs rewriting. Group names are generated from each group's top members. Never refer to a skill community or role cluster by its number, because Louvain renumbers groups on every run. Set names in `docs/community_names.csv`.

Where to start:
- `src_big/preprocessing/README_pre_processing.md`: cleaning and title classification of the main dataset.
- `src_big/analysis/README_analysis.md`: PCY, skill communities, role map, validation and tuning.
- `src_small/analysis/README.md`: salaries from the small dataset.
- `docs/GLOSSARY.md` and `docs/adr/`: project terms and the decisions behind the pipeline.

What are we currently working on:
- Jakob: Proper topic/clustering using NLP-methods on the small dataset.
