# LinkedIn_Skill_Map
This project analyzes large-scale LinkedIn job posting data to map skill relationships and identify career opportunities across occupations

> **Provisional results.** `results/analysis/full` and `results/salary` come from the full dataset with the current skill-graph parameters. The parameters are being tuned (`src_big/analysis/tuning.py`). Once they are final, the results, the notebooks in `src_big/visualization` and `src_small/visualization`, and their pages will be regenerated. Until then, do not quote numbers from them, and never refer to a skill community or role cluster by its number.

Where to start:
- `src_big/preprocessing/README_pre_processing.md`: cleaning and title classification of the main dataset.
- `src_big/analysis/README_analysis.md`: PCY, skill communities, role map, validation and tuning.
- `src_small/analysis/README.md`: salaries from the small dataset.
- `docs/GLOSSARY.md` and `docs/adr/`: project terms and the decisions behind the pipeline.

What are we currently working on:
- Jakob: Proper topic/clustering using NLP-methods on the small dataset.
