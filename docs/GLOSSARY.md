# Glossary

| Term | Meaning in this project |
| --- | --- |
| Posting | One observed LinkedIn advertisement, identified by `job_link`. |
| Skill | A term in a posting's skill list that describes something the worker does or knows, including domain knowledge such as `accounts payable`. |
| Non-skill term | A term excluded from the skill vocabulary because it names a benefit (`dental insurance`), an education requirement (`bachelor's degree`) or an occupation (`registered nurse`, `physician`). Occupations are excluded because they would repeat the role label. |
| Standardized role | Canonical occupation assigned from the posting title by the existing classification notebook. |
| Role family | A broad occupational area (e.g. healthcare, finance) that groups standardized roles in the title taxonomy. Fixed by the taxonomy, not discovered from skills. |
| Classification similarity | How closely a posting's title matches its standardized role. Postings below 0.45 are treated as unclassified and excluded from role profiles. |
| Skill community | A set of skills grouped by Louvain on the specialized skill graph. Community IDs identify groups within a particular partition. |
| Role profile | One prevalence value per community. A community's value is the share of a role's pilot postings with at least one mapped skill in that community. A posting can contribute to multiple communities. |
| Coverage | Share of a role's pilot postings with at least one skill in the selected partition. |
| Role similarity | Cosine similarity between two role profiles. A high score reflects similar community patterns in the observed postings. |
| Role cluster | A set of standardized roles grouped by Louvain on the role similarity graph. Distinct from a skill community (groups of skills) and a role family (taxonomy groups). |
| Skill lift | How much more often a role's postings ask for a skill (or skill community) than postings across the whole market. High lift marks what sets a role apart; high prevalence marks what it commonly needs. |
