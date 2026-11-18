"""Attach small-dataset salaries to standardized roles, role clusters and skill communities.

The small dataset's titles are cleaned and classified with the same module as
the main dataset (src_common/title_classification.py), so a title gets the same
role in both. Salary cleaning follows cleaning_small.ipynb: keep positive
normalized salaries within two standard deviations of the mean on a log scale.

    python src_small/analysis/salary.py --results results/analysis/full

writes to results/salary/:

  role_salary.csv             one row per role with a classified salary posting
  role_cluster_salary.csv     median of the role medians in each role cluster
  skill_community_salary.csv  mean of role medians, weighted by how often each role asks for the community

Role clusters and skill communities change with the analysis parameters, so
rerun this after every full analysis run. Title classification is cached in
data/processed/small_dataset_title_mapping.csv and reused while the taxonomy and
model are unchanged.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src_common"))
sys.path.insert(0, str(ROOT / "src_big" / "analysis"))
from community_labels import load_labels  # noqa: E402
from title_classification import (  # noqa: E402
    MIN_TITLE_SIMILARITY, clean_job_title, classify_titles, is_volunteer, prepare_aliases,
)

MODEL_NAME = "TechWolf/JobBERT-v2"
MIN_SALARY_POSTINGS = 10


def load_salaries(path):
    """Return small-dataset postings with a plausible yearly salary and a cleaned title."""
    postings = pd.read_csv(path, usecols=["job_id", "title", "normalized_salary", "pay_period"])
    postings = postings[postings["normalized_salary"].gt(0)]
    log_salary = np.log(postings["normalized_salary"])
    lower = np.exp(log_salary.mean() - 2 * log_salary.std())
    upper = np.exp(log_salary.mean() + 2 * log_salary.std())
    postings = postings[postings["normalized_salary"].between(lower, upper)].copy()
    postings = postings[~is_volunteer(postings["title"])]
    postings["job_title_clean"] = postings["title"].map(clean_job_title)
    postings = postings[postings["job_title_clean"].ne("")]
    print(f"Salary postings kept: {len(postings):,} (cut-offs ${lower:,.0f} to ${upper:,.0f})", flush=True)
    return postings


def classify(titles, cache_path):
    """Classify unique cleaned titles, reusing the cache when taxonomy and model are unchanged."""
    aliases, _ = prepare_aliases()
    fingerprint = hashlib.sha1(
        "\n".join([MODEL_NAME, *aliases["alias"], *sorted(set(titles))]).encode("utf-8")
    ).hexdigest()[:12]
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if cached["fingerprint"].eq(fingerprint).all():
            print("Reusing cached title classification.", flush=True)
            return cached
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    mapping = classify_titles(titles, model)
    mapping["model"] = MODEL_NAME
    mapping["fingerprint"] = fingerprint
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(cache_path, index=False)
    return mapping


def role_salaries(postings):
    """Median, quartiles and posting count of each role's salaries."""
    grouped = postings.groupby("standardized_role")["normalized_salary"]
    table = pd.DataFrame({
        "postings": grouped.size(),
        "median_salary": grouped.median(),
        "p25_salary": grouped.quantile(0.25),
        "p75_salary": grouped.quantile(0.75),
        "mean_salary": grouped.mean(),
    })
    table["role_family"] = postings.groupby("standardized_role")["role_family"].first()
    table["reliable"] = table["postings"].ge(MIN_SALARY_POSTINGS)
    return table.rename_axis("role").reset_index()


def cluster_salaries(roles, results_dir, labels):
    """Median of the reliable role medians in each role cluster, so every role counts once."""
    membership = pd.read_csv(results_dir / "role_cluster_membership.csv")
    reliable = roles.loc[roles["reliable"]].set_index("role")
    rows = []
    for cluster, group in membership.groupby("role_cluster"):
        medians = reliable["median_salary"].reindex(group["standardized_role"]).dropna()
        rows.append({
            "role_cluster": cluster,
            "label": labels.get(cluster),
            "n_roles": len(group),
            "roles_with_salary": len(medians),
            "postings": int(reliable["postings"].reindex(medians.index).sum()),
            "median_salary": medians.median(),
            "p25_salary": medians.quantile(0.25),
            "p75_salary": medians.quantile(0.75),
        })
    return pd.DataFrame(rows)


def community_salaries(roles, results_dir, labels):
    """Mean role median salary, weighted by the share of each role's postings asking for the community.

    An association between roles, not the effect of a skill on pay.
    """
    profiles = pd.read_csv(results_dir / "role_community_profiles.csv").set_index("standardized_role")
    reliable = roles.loc[roles["reliable"]].set_index("role")["median_salary"]
    profiles = profiles.loc[profiles.index.isin(reliable.index)]
    salary = reliable.loc[profiles.index]
    rows = []
    for column in profiles.columns:
        weights = profiles[column]
        rows.append({
            "community": int(column),
            "label": labels.get(int(column)),
            "weighted_salary": float((weights * salary).sum() / weights.sum()),
            "roles": int(weights.gt(0).sum()),
        })
    return pd.DataFrame(rows).sort_values("weighted_salary", ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "raw" / "small_dataset.csv")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "analysis" / "full")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "salary")
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "processed" / "small_dataset_title_mapping.csv")
    args = parser.parse_args()

    postings = load_salaries(args.input)
    mapping = classify(postings["job_title_clean"], args.cache)
    postings = postings.merge(
        mapping[["job_title_clean", "standardized_role", "role_family", "similarity"]],
        on="job_title_clean", how="left", validate="many_to_one",
    )
    classified = postings["similarity"].ge(MIN_TITLE_SIMILARITY)
    print(f"Classified at similarity >= {MIN_TITLE_SIMILARITY}: {classified.sum():,} of {len(postings):,} "
          f"({classified.mean():.1%})", flush=True)
    postings = postings[classified]

    labels = load_labels(args.results)
    cluster_labels = labels.query("kind == 'role_cluster'").set_index("id")["label"].to_dict()
    community_labels = labels.query("kind == 'skill_community'").set_index("id")["label"].to_dict()

    roles = role_salaries(postings)
    args.output.mkdir(parents=True, exist_ok=True)
    roles.to_csv(args.output / "role_salary.csv", index=False)
    cluster_salaries(roles, args.results, cluster_labels).to_csv(args.output / "role_cluster_salary.csv", index=False)
    community_salaries(roles, args.results, community_labels).to_csv(
        args.output / "skill_community_salary.csv", index=False,
    )
    print(f"Roles with at least {MIN_SALARY_POSTINGS} salary postings: {int(roles['reliable'].sum())} "
          f"of {len(roles)}. Saved to {args.output}")


if __name__ == "__main__":
    main()
