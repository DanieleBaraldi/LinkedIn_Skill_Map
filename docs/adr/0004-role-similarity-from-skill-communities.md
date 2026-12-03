# 0004. Keep role similarity on skill-community profiles and report the skill-level gap as a limitation

## Context

Role similarity is the cosine between role profiles, where each profile has one
value per skill community. `validation.py` compares this with cosine over
individual skills, on three samples at each size (seeds 42, 7 and 2024).

At 100,000 postings, with the settings before and after tuning (ADR 0005):

| Measure | Before tuning | After tuning |
| --- | --- | --- |
| Skill communities, median ARI between samples | 0.73 | 0.82 |
| Role neighbours shared across samples, community profiles | 48% | 52% |
| Role neighbours shared across samples, skill-level profiles | 69% | 68% |
| Nearest neighbours shared by the two methods | 47% | 52% |
| Role clusters, median ARI between samples | 0.44 | 0.51 |

When the two methods disagree, the skill-level neighbours are often more
plausible. Before tuning, the nearest neighbours of banker under community
profiles were technicians, and those of nurse manager were therapists. After
tuning, those of property manager are financial consultant, credit analyst and
warehouse manager. Skill-level profiles give office manager and healthcare
administrator. A community merges skills that different roles use for
different reasons, and a skill that moves between communities shifts every
profile that uses it.

## Decision

Keep community profiles for role similarity, role neighbours and role
clusters. Report the comparison with skill-level profiles as a limitation of the
project.

The project's approach is to compare roles through groups of skills. Skill-level
similarity would remove skill communities from the role map and leave them only
as a description.

## Consequences

Role neighbours and role clusters should be presented as indicative, not as a
fixed structure. Tuning narrowed the gap with skill-level profiles but did not
close it. `results/analysis/validation_50000` and `validation_100000` hold the
figures for the tuned settings.
`validation.py` keeps the skill-level comparison, so the gap can be measured
again after any change.
