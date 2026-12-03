# LinkedIn Job Classification Pipeline — Pre-processing README

## Purpose

This stage prepares the LinkedIn job-posting data for the later skill-network and job-market analyses.

The pipeline combines two main tasks:

1. **cleaning and standardizing the skill baskets** associated with each job posting;
2. **standardizing raw LinkedIn job titles** into a manageable set of canonical occupations.

The final output is a classified job-level dataset that preserves the cleaned skill baskets and adds a standardized occupational label to each posting.

---

## Input data

The pipeline uses two source files:

- `data/raw/job_skills.csv`
  - `job_link`
  - `job_skills`

- `data/raw/linkedin_job_postings.csv`
  - `job_link`
  - raw job-title column (`job_title` or `title`)

The datasets are joined through `job_link`.

---

## 1. Skill-basket construction

Each job posting is treated as a basket of skills.

The original comma-separated `job_skills` field is converted into a Python list.

Example:

```text
"Python, SQL, Machine Learning"
```

becomes:

```python
["python", "sql", "machine learning"]
```

Basic normalization includes:

- HTML decoding;
- lowercase conversion;
- removal of leading/trailing spaces;
- collapsing repeated whitespace;
- removing duplicate skills within the same job posting.

Punctuation is deliberately preserved because characters such as `+`, `#` or `.` can be meaningful in technology names such as `C++`, `C#` and `.NET`.

---

## 2. Skill-name normalization

Frequent obvious variants are mapped to a common representation.

Examples include:

```text
problemsolving          -> problem solving
team work               -> teamwork
microsoft excel         -> excel
ms office               -> microsoft office
communication skills    -> communication
```

The mapping is intentionally conservative: semantically different concepts are not merged simply because their names are similar.

After the mapping step, duplicates are removed again inside each job basket.

---

## 3. Removal of clear non-skills

Terms that clearly represent benefits, educational requirements or non-skill attributes are excluded from the skill vocabulary.

Examples include:

```text
paid time off
life insurance
health insurance
dental insurance
high school diploma
bachelor's degree
equal opportunity employer
```

Occupation names such as `registered nurse` and `physician` are also removed from the **skill vocabulary**, because they would repeat the role label. They remain valid occupations in the job-title taxonomy. Domain terms such as `healthcare` and `accounts payable` are kept as skills.

The list lives in `src_common/skill_vocabulary.py`. The PCY stage imports the same list, so there is only one definition.

---

## 4. Extreme basket filtering

The number of skills per posting (`n_skills`) was inspected empirically.

The observed upper-tail quantiles showed that unusually large baskets often contained fragments of job descriptions rather than genuine skill lists.

The current rule is therefore:

```python
MAX_SKILLS = 48
```

Only postings with:

```text
n_skills <= 48
```

are retained.

This corresponds approximately to excluding the most extreme 2.5% of baskets in the inspected dataset.

The filter improves both data quality and computational efficiency, because the number of possible pairs in a basket grows as:

\[
\binom{k}{2} = \frac{k(k-1)}{2}
\]

---

## 5. Job-title join

Cleaned skill postings are inner-joined with the LinkedIn job-posting dataset through:

```text
job_link
```

The observed retention rate of this join was 100% in the working dataset.

This adds the raw `job_title` to every retained posting.

---

## 6. Job-title cleaning

Raw job titles are normalized before matching:

- HTML decoding and lowercase conversion;
- removing bracketed text, pay (`$2,126 per week`), requisition IDs and long codes, and `job in <place>` suffixes;
- removing a leading `travel` before nurse and allied-health titles;
- collapsing whitespace and dangling separators.

Seniority and specialization are kept. A title that is only a bracket keeps its contents. Postings whose title starts with `volunteer:` are dropped. See `docs/adr/0003-title-classification-cleanup.md`.

The title cleaning, the taxonomy and the classifier are in `src_common/title_classification.py`. The small dataset's salary analysis classifies its titles with the same module, so a title gets the same role in both datasets. Edit the taxonomy there, not in the notebook.

---

## 7. Canonical occupation taxonomy

A custom taxonomy is used to map raw LinkedIn titles to standardized occupations.

The taxonomy is organized into:

### Role families

Broad occupational areas such as:

```text
data & analytics
artificial intelligence
software development
human resources
finance
healthcare
engineering
sales & business development
```

### Canonical roles

Examples:

```text
data analyst
data scientist
machine learning engineer
registered nurse
financial analyst
project manager
human resources manager
```

### Aliases

Each canonical role can include alternative titles or abbreviations.

Example:

```text
canonical role: registered nurse

aliases:
- rn
- staff nurse
- registered professional nurse
```

Aliases are not treated as separate occupations.

This prevents artificial ambiguity between semantically equivalent labels.

---

## 8. Taxonomy validation

Before classification, the pipeline checks whether the same alias has been assigned to multiple canonical occupations.

Conflicting aliases are excluded from the automatic matching stage to avoid ambiguous mappings.

---

## 9. Efficient classification strategy

The full dataset contains more than one million job postings, so classification is not performed independently for every row.

Instead:

```text
all job postings
      |
      v
clean job titles
      |
      v
unique cleaned titles
      |
      v
classification
      |
      v
lookup table
      |
      v
merge back to full dataset
```

This substantially reduces the number of embeddings that need to be computed.

---

## 10. Exact matching before embeddings

Before using an NLP model, titles that exactly match a canonical role or alias are resolved directly.

Example:

```text
job title: data analyst
alias:     data analyst
```

This classification is stored with:

```text
classification_method = exact_alias
```

Only titles that cannot be resolved exactly are sent to the embedding model.

---

## 11. Semantic job-title classification

The remaining unique titles are classified using a SentenceTransformer model.

The notebook allows the model to be changed through a single variable:

```python
MODEL_NAME = "TechWolf/JobBERT-v2"
```

or:

```python
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
```

For every job title, the model computes semantic similarity with the taxonomy aliases.

Aliases are then aggregated at the **canonical-role level**.

The score assigned to an occupation is the maximum similarity among its aliases.

For every title the pipeline stores:

```text
standardized_role
matched_alias
similarity
second_role
second_alias
second_similarity
margin
role_family
classification_method
model
```

where:

```text
margin = best similarity - second-best similarity
```

The margin is used as an uncertainty indicator rather than as a trigger for using job descriptions.

---

## 12. Chunked processing

Embedding-based classification is performed in chunks to keep memory usage bounded.

The notebook automatically selects conservative batch/chunk sizes depending on whether a CUDA GPU is available.

This makes it possible to classify a large number of unique titles without loading the complete similarity matrix into memory at once.

---

## 13. Outputs

Two CSV files are generated.

### `job_title_mapping.csv`

A compact lookup table containing one row per unique cleaned job title and its standardized occupation.

This is the most important reusable output because the expensive embedding computation does not need to be repeated.

### `linkedin_jobs_classified.csv`

The complete job-level dataset after the classification lookup is merged back to the cleaned postings.

It contains the original job information together with:

- cleaned skill baskets;
- `n_skills`;
- raw and cleaned job title;
- standardized role;
- role family;
- similarity and margin diagnostics.

This file is the main input for the later PCY skill-network analysis.

---

## Current methodological status

The pre-processing pipeline is considered operational.

The main design choices currently in use are:

```text
Maximum skills per posting: 48
Job-title classification: canonical role + aliases
Primary domain model: TechWolf/JobBERT-v2
Fallback/comparison model: all-MiniLM-L6-v2
Classification unit: unique cleaned job titles
```

The standardized roles will later be used to construct **role × skill profiles** and compare occupations with similar skill requirements.
