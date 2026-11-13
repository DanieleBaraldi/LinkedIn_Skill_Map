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
  found from the occupation word in each title, at any similarity. Review
  the list by hand. A first pass looked only below 0.5 and missed
  veterinarians, who were assigned to physician with high similarity.
- Drop volunteer postings.
- After re-classification, treat postings below 0.45 similarity as
  unclassified. Exclude them from role profiles but keep them for PCY and
  skill communities, which do not use titles.

No language filter is applied. The dataset covers the US, UK, Canada and
Australia. Most French titles from Quebec score below 0.45 and are excluded by
the threshold.

## Consequences

At 0.45, 8.4% of postings are excluded from role profiles. Changing the
taxonomy requires re-classifying all of the roughly 470,000 unique titles. The threshold is a judgement made from
manual samples, not a measured precision. It was first set at 0.4. After
re-classification, about half of a sample of titles between 0.40 and 0.45 had
the wrong role, so it was raised to 0.45.
