"""Prepare classified postings and discover frequent skill pairs with PCY."""

import ast
from collections import Counter
from itertools import combinations
from math import ceil

import numpy as np
import pandas as pd


PCY_NON_SKILLS = {
    '401(k) plan',
    '401k retirement plan',
    '401k retirement savings plan',
    'accounts payable',
    'accounts receivable',
    'background check',
    'confidentiality',
    'credentials',
    'cv',
    'dental',
    'dental benefits',
    'dental coverage',
    'dental insurance',
    'drug screening',
    'email alerts',
    'employee assistance program',
    'employee stock purchase plan',
    'guaranteed hours',
    'health insurance',
    'healthcare',
    'holiday pay',
    'identity theft protection',
    'job search',
    'life insurance',
    'longterm disability',
    'medical',
    'medical benefits',
    'medical coverage',
    'medical insurance',
    'nurse practitioner',
    'paid time off',
    'paid vacation',
    'physician',
    'physician assistant',
    'professional profile',
    'referral bonus',
    'referral bonuses',
    'registered nurse',
    'rn',
    'shortterm disability',
    'travel nursing',
    'tuition reimbursement',
    'vision',
    'vision benefits',
    'vision coverage',
    'vision insurance',
    'weekly pay',
}

PAIR_COLUMNS = [
    "skill_1", "skill_2", "pair_count", "support", "skill_1_count",
    "skill_2_count", "confidence_1_to_2", "confidence_2_to_1", "lift",
    "jaccard", "edge_score",
]


def _clean_skills(value):
    """Read the list stored in a CSV cell and keep each eligible skill once."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return []
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(
        skill for skill in value if isinstance(skill, str) and skill not in PCY_NON_SKILLS
    ))


def load_postings(path, *, sample_size=10_000, seed=42):
    """Read just the required columns and select rows with nonempty baskets.

    Pass sample_size=None to keep every eligible row. Sampling happens after
    cleaning, matching the exploration notebook's sampling population.
    """
    required = ["job_link", "standardized_role", "role_family", "skills"]
    postings = pd.read_csv(path, usecols=required)
    input_rows = len(postings)
    postings["skills_pcy"] = postings.pop("skills").map(_clean_skills)
    postings = postings.loc[postings["skills_pcy"].map(bool)]
    eligible_rows = len(postings)
    if not eligible_rows:
        raise ValueError("No postings have a nonempty cleaned skill basket.")
    if sample_size is not None:
        if not 1 <= sample_size <= eligible_rows:
            raise ValueError(
                f"Cannot sample {sample_size:,} rows from {eligible_rows:,} eligible postings."
            )
        postings = postings.sample(n=sample_size, random_state=seed)
    return postings, {"input_rows": input_rows, "eligible_rows": eligible_rows}


def _pair_hash(first, second, n_buckets):
    """Use the same deterministic pair hash as the PCY notebook."""
    return (first * 1_000_003 + second * 9_176) % n_buckets


def pcy_pass1(baskets, n_items, n_buckets):
    """Count individual skills and hash every co-occurring pair into a bucket."""
    singleton_counts = np.zeros(n_items, dtype=np.int64)
    bucket_counts = np.zeros(n_buckets, dtype=np.int64)
    for basket in baskets:
        for item in basket:
            singleton_counts[item] += 1
        for first, second in combinations(basket, 2):
            bucket_counts[_pair_hash(first, second, n_buckets)] += 1
    return singleton_counts, bucket_counts


def pcy_pass2(baskets, singleton_counts, bucket_counts, min_count):
    """Count candidate pairs exactly after singleton and hash-bucket filtering."""
    frequent_items = singleton_counts >= min_count
    frequent_buckets = bucket_counts >= min_count
    n_buckets = len(bucket_counts)
    candidates = Counter()
    for basket in baskets:
        filtered = [item for item in basket if frequent_items[item]]
        for first, second in combinations(filtered, 2):
            if frequent_buckets[_pair_hash(first, second, n_buckets)]:
                candidates[first, second] += 1
    return {pair: count for pair, count in candidates.items() if count >= min_count}


def _pair_table(frequent_pairs, singleton_counts, skills, n_postings):
    rows = []
    for (first, second), count in frequent_pairs.items():
        first_count, second_count = int(singleton_counts[first]), int(singleton_counts[second])
        support = count / n_postings
        lift = support / ((first_count / n_postings) * (second_count / n_postings))
        rows.append((
            skills[first], skills[second], count, support, first_count, second_count,
            count / first_count, count / second_count, lift,
            count / (first_count + second_count - count),
        ))
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS[:-1])
    pairs["edge_score"] = np.log1p(pairs["pair_count"].astype(float)) * np.log(
        pairs["lift"].astype(float).clip(lower=1.0)
    )
    return pairs


def run_pcy(postings, *, min_support=0.0025, n_buckets=250_000):
    """Return frequent-pair metrics, skill prevalence and the support count."""
    if postings.empty or not 0 < min_support <= 1 or n_buckets < 1:
        raise ValueError("PCY requires postings, support in (0, 1] and positive buckets.")
    skills = sorted({skill for basket in postings["skills_pcy"] for skill in basket})
    skill_ids = {skill: index for index, skill in enumerate(skills)}
    baskets = [sorted(skill_ids[skill] for skill in basket) for basket in postings["skills_pcy"]]
    singleton_counts, bucket_counts = pcy_pass1(baskets, len(skills), n_buckets)
    min_count = ceil(min_support * len(postings))
    frequent_pairs = pcy_pass2(baskets, singleton_counts, bucket_counts, min_count)
    pairs = _pair_table(frequent_pairs, singleton_counts, skills, len(postings))
    prevalence = dict(zip(skills, singleton_counts / len(postings)))
    return pairs, prevalence, min_count
