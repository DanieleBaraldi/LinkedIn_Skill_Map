# 0005. Choose the skill-graph parameters by a stability rule

## Context

The skill-graph parameters were set on a 10,000-posting pilot: minimum support
0.25%, minimum lift 1.2, maximum prevalence 10% and Louvain resolution 3. There
is no ground truth for skill communities, so they cannot be tuned for accuracy.
They can be tuned for stability and size, with a rule fixed before the run.

## Decision

`src_big/analysis/tuning.py` ran every combination of four parameters on the
three 100,000-posting validation samples (seeds 42, 7 and 2024):

| Parameter | Values |
| --- | --- |
| Minimum support | 0.1%, 0.25%, 0.5% |
| Minimum lift | 1.2, 1.5, 2.0 |
| Maximum prevalence | 5%, 10%, 15% |
| Skill resolution | 1, 2, 3, 4 |

The rule, agreed before the run, picks the combination with the most skill
communities among those where:

- the median ARI between samples is at least 0.6;
- the median ARI between five Louvain seeds is at least 0.8;
- no community found by Louvain has fewer than three skills;
- there are at most 30 communities.

Ties are broken by neighbour stability. The current settings are kept if they
tie within noise.

The first run had no passing combination, because every combination had a
two-skill community. These are isolated components of the graph with no link
to any other skill, such as barber license and cosmetology license. Louvain
cannot merge them at any resolution. The size rule was therefore applied only
to communities that Louvain splits off a larger component. With that change,
44 combinations pass.

Chosen settings: **minimum support 0.25%, minimum lift 1.5, maximum prevalence
15%, skill resolution 4.** Role-map settings are unchanged.

| | Communities | Skills | Sample ARI | Seed ARI | Modularity | Neighbour stability |
| --- | --- | --- | --- | --- | --- | --- |
| Chosen | 29 | 238 | 0.82 | 0.89 | 0.56 | 0.53 |
| Previous | 24 | 224 | 0.73 | 0.82 | 0.62 | 0.48 |

Medians over the three samples, at 100,000 postings each.

## Consequences

- **Stability.** The chosen settings are more stable than the previous ones
  across samples, across seeds and for role neighbours. The gain in neighbour
  stability, 5 points, is larger than its variation between sample pairs,
  about 3 points.
- **Cost.** Modularity is lower, so communities are less sharply separated.
  Skills found in 10% to 15% of postings now take part, and they are more
  generic.
- **Parameter effects.**
  - Minimum support 0.1% gave more than 30 communities in every combination.
  - Minimum support 0.5% left only 58 to 114 skills.
  - Lift 1.2 and 1.5 gave almost identical results.
  - Resolution and maximum prevalence decided the outcome.
- **Limitations.**
  - Parameters were chosen and evaluated on the same three samples, so the
    stability figures may be slightly optimistic.
  - The rule favours the largest number of communities allowed, and the
    chosen settings sit just below the cap of 30.
- **Supersedes.** These values replace the lift of 1.2 in ADR 0002. The
  principle of ADR 0002, filtering only by shares and ratios, is unchanged.
  `validation.py` was rerun with the chosen settings. It confirms the tuning
  figures: skill-community ARI 0.82, neighbour stability 52%. ADR 0004 reports
  both sets of figures.

`results/analysis/tuning_100000/` holds every combination's measures and the
selection.
