# Glossary

| Term | Meaning in this project |
| --- | --- |
| Posting | One observed LinkedIn advertisement, identified by `job_link`. |
| Standardized role | Canonical occupation assigned from the posting title by the existing classification notebook. |
| Skill community | A set of skills grouped by Louvain on the specialized skill graph. Community IDs identify groups within a particular partition. |
| Role profile | One prevalence value per community. A community's value is the share of a role's pilot postings with at least one mapped skill in that community. A posting can contribute to multiple communities. |
| Coverage | Share of a role's pilot postings with at least one skill in the selected partition. |
| Role similarity | Cosine similarity between two role profiles. A high score reflects similar community patterns in the observed postings. |
