"""Check whether the pilot results hold across samples and against a skill-level baseline.

Sample stability (pass bar agreed before looking at results):
  skill communities  median ARI >= 0.6 on the skills both samples share
  role neighbours    reported as mean overlap of each role's nearest neighbours,
                     for community profiles and for skill-level profiles

Skill-level baseline: cosine similarity over individual skills, compared with
the community-profile cosine used for the role map.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from pcy import load_postings, run_pcy
from role_clusters import cluster_roles
from role_similarity import build_role_map
from skill_communities import build_skill_network, partition_skills

SKILL_ARI_BAR = 0.6


def run_pilot(postings, *, louvain_seed=42, min_lift=1.5, max_prevalence=0.15,
              skill_resolution=4.0, role_resolution=1.5, **role_map_settings):
    """Run PCY, skill communities, the role map and role clusters on one sample.

    The defaults are the tuned settings used by run_analysis.py (docs/adr/0005).
    """
    pairs, prevalence, _ = run_pcy(postings)
    graph, _ = build_skill_network(pairs, prevalence, min_lift=min_lift, max_prevalence=max_prevalence)
    skills = partition_skills(graph, resolution=skill_resolution, seed=louvain_seed)
    roles, profiles, edges = build_role_map(postings, skills, **role_map_settings)
    _, clusters, _ = cluster_roles(roles, edges, resolution=role_resolution, seed=louvain_seed)
    eligible = roles.index[roles["in_map"]]
    return {
        "skills": skills, "roles": roles, "clusters": clusters,
        "profiles": profiles.loc[eligible],
        "skill_profiles": skill_profiles(postings, skills, roles),
    }


def skill_profiles(postings, skills, roles):
    """Share of each eligible role's postings that mention each skill.

    Uses the same vocabulary as the specialized partition.
    """
    eligible = roles.index[roles["in_map"]]
    jobs = postings.loc[postings["standardized_role"].isin(eligible)].drop_duplicates("job_link")
    hits = jobs.explode("skills_pcy")
    hits = hits.loc[hits["skills_pcy"].isin(set(skills["skill"]))]
    return (
        hits.groupby(["standardized_role", "skills_pcy"])["job_link"].nunique()
        .unstack(fill_value=0)
        .reindex(eligible, fill_value=0)
        .div(roles.loc[eligible, "n_postings"], axis=0)
    )


def _unit(frame):
    values = frame.to_numpy(dtype=float)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return pd.DataFrame(values / np.where(norms == 0, 1, norms), index=frame.index)


def nearest_neighbours(profiles, k=3):
    """Return each role's k most similar roles by cosine similarity."""
    unit = _unit(profiles)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity.values, -np.inf)
    return {
        role: list(similarity.loc[role].nlargest(k).index)
        for role in similarity.index
    }


def neighbour_overlap(first, second):
    """Mean share of nearest neighbours two runs agree on, over roles in both."""
    shared = sorted(set(first) & set(second))
    if not shared:
        return np.nan, 0
    overlaps = [
        len(set(first[role]) & set(second[role])) / len(first[role]) for role in shared
    ]
    return float(np.mean(overlaps)), len(shared)


def sample_stability(eligible, sample_seeds, *, sample_size=10_000, **settings):
    """Run the pilot on several samples and compare every pair of runs."""
    runs = {}
    for seed in sample_seeds:
        sample = eligible.sample(n=sample_size, random_state=seed)
        runs[seed] = run_pilot(sample, **settings)
        print(f"Sample seed {seed}: {len(runs[seed]['skills'])} skills, "
              f"{int(runs[seed]['roles']['in_map'].sum())} roles in map", flush=True)

    rows = []
    for a, b in combinations(sample_seeds, 2):
        skills_a = runs[a]["skills"].set_index("skill")["community"]
        skills_b = runs[b]["skills"].set_index("skill")["community"]
        shared_skills = skills_a.index.intersection(skills_b.index)
        clusters_a = runs[a]["clusters"].set_index("standardized_role")["role_cluster"]
        clusters_b = runs[b]["clusters"].set_index("standardized_role")["role_cluster"]
        shared_roles = clusters_a.index.intersection(clusters_b.index)
        overlap, _ = neighbour_overlap(
            nearest_neighbours(runs[a]["profiles"]), nearest_neighbours(runs[b]["profiles"]),
        )
        skill_overlap, _ = neighbour_overlap(
            nearest_neighbours(runs[a]["skill_profiles"]), nearest_neighbours(runs[b]["skill_profiles"]),
        )
        rows.append({
            "seed_a": a, "seed_b": b,
            "shared_skills": len(shared_skills),
            "skill_ari": adjusted_rand_score(skills_a[shared_skills], skills_b[shared_skills]),
            "shared_roles": len(shared_roles),
            "role_cluster_ari": adjusted_rand_score(clusters_a[shared_roles], clusters_b[shared_roles]),
            "neighbour_overlap": overlap,
            "skill_neighbour_overlap": skill_overlap,
        })
    return pd.DataFrame(rows), runs


def skill_level_comparison(run, k=3):
    """Compare each role's nearest neighbours under community and skill-level cosine."""
    community = nearest_neighbours(run["profiles"], k)
    skill_level = nearest_neighbours(run["skill_profiles"], k)
    rows = []
    for role in run["profiles"].index:
        rows.append({
            "standardized_role": role,
            "n_postings": int(run["roles"].loc[role, "n_postings"]),
            "overlap": len(set(community[role]) & set(skill_level[role])) / k,
            "community_neighbours": " | ".join(community[role]),
            "skill_neighbours": " | ".join(skill_level[role]),
        })
    return pd.DataFrame(rows).sort_values(["overlap", "n_postings"], ascending=[True, False])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[2]
                        / "data" / "processed" / "linkedin_jobs_classified.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=10_000)
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[42, 7, 2024])
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    eligible, counts = load_postings(args.input, sample_size=None)
    print(f"{len(eligible):,} eligible postings", flush=True)
    stability, runs = sample_stability(eligible, args.sample_seeds, sample_size=args.sample_size)
    baseline = skill_level_comparison(runs[args.sample_seeds[0]])

    median_ari = float(stability["skill_ari"].median())
    summary = {
        **counts,
        "sample_size": args.sample_size,
        "sample_seeds": args.sample_seeds,
        "skill_ari_median": median_ari,
        "skill_ari_bar": SKILL_ARI_BAR,
        "skill_communities_pass": median_ari >= SKILL_ARI_BAR,
        "role_cluster_ari_median": float(stability["role_cluster_ari"].median()),
        "neighbour_overlap_mean": float(stability["neighbour_overlap"].mean()),
        "skill_neighbour_overlap_mean": float(stability["skill_neighbour_overlap"].mean()),
        "baseline_reference_seed": args.sample_seeds[0],
        "baseline_mean_overlap": float(baseline["overlap"].mean()),
        "baseline_roles_no_shared_neighbour": int(baseline["overlap"].eq(0).sum()),
    }
    args.output.mkdir(parents=True)
    stability.to_csv(args.output / "sample_stability.csv", index=False)
    baseline.to_csv(args.output / "skill_level_baseline.csv", index=False)
    (args.output / "validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(stability.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
