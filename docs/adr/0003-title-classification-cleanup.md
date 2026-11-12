# 0003. Clean titles, extend the taxonomy and exclude low-similarity postings

## Context

Every job title is assigned to the nearest standardized role, even when the
match is poor. In the first classification, 93% of postings were classified
by embedding. Of those, 21% scored below 0.5 similarity. A manual sample showed
two separate problems:

1. Correct roles with low scores, because pay, location and requisition IDs in
   the title lowered the similarity, e.g.
   `travel nurse rn - icu - $2,126 per week` at 0.39.
2. Occupations missing from the taxonomy, forced into an unrelated role, e.g.
   pilots as mechanics and veterinarians as physicians. Some of these scored
   above 0.5.

A similarity threshold alone would remove many correct nurse postings and keep
some wrong assignments.

## Decision

- Remove pay, bracketed text, requisition IDs and similar title noise before
  matching.
- Add any missing occupation that covers at least about 0.2% of postings,
  found by grouping titles that score below 0.5. Review the list by hand.
- Drop volunteer postings.
- After re-classification, treat postings below 0.4 similarity as
  unclassified. Exclude them from role profiles but keep them for PCY and
  skill communities, which do not use titles.

No language filter is applied. The dataset covers the US, UK, Canada and
Australia. Most French titles from Quebec score below 0.4 and are excluded by
the threshold.

## Consequences

About 5% of postings are excluded from role profiles. The exact share is known
after re-classification. Changing the taxonomy requires re-classifying all of
the roughly 550,000 unique titles. The threshold of 0.4 is a judgement made
from a manual sample, not a measured precision.
