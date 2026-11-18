# 0004. Keep role similarity on skill-community profiles and report the skill-level gap as a limitation

## Context

Role similarity is the cosine between role profiles, where each profile has one
value per skill community. The pilot validation compared this with cosine over
individual skills, on three samples at each size (seeds 42, 7 and 2024).

At 100,000 postings:

- Skill communities are stable across samples (median ARI 0.73).
- A role's three nearest neighbours agree across samples 48% of the time with
  community profiles and 69% with skill-level profiles.
- The two methods share 47% of nearest neighbours.
- Role clusters are unstable across samples (median ARI 0.44).

When the two methods disagree, the skill-level neighbours are often more
plausible. For example, with community profiles the nearest neighbours of
banker are technicians, and the nearest neighbours of nurse manager are
therapists. A community merges skills that different roles use for different
reasons, and a skill that moves between communities shifts every profile that
uses it.

## Decision

Keep community profiles for role similarity, role neighbours and role
clusters. Report the comparison with skill-level profiles as a limitation of the
project.

The project's approach is to compare roles through groups of skills. Skill-level
similarity would remove skill communities from the role map and leave them only
as a description.

## Consequences

Role neighbours and role clusters should be presented as indicative, not as a
fixed structure. Any parameter tuning reports neighbour stability alongside
these baseline figures. If tuning changes them, update this record.
`validation.py` keeps the skill-level comparison, so the gap can be measured
again after any change.
