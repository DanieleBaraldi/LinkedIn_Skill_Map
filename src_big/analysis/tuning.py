"""Tune the skill-graph parameters on the validation samples.

Every combination of minimum support, minimum lift, maximum prevalence and
skill resolution is run on the same samples as validation.py. Each row of
tuning.csv reports one combination:

  sample_ari           median ARI of skill communities between samples, on shared skills
  seed_ari             median ARI between Louvain seeds on the same sample
  n_communities        median number of skill communities
  smallest_community   smallest community in any sample
  smallest_louvain_group  smallest community in any sample that is not a whole
                       connected component of the graph (see smallest_louvain_group)
  n_skills             median number of skills in the partition
  modularity           median modularity of the partition (resolution 1)
  neighbour_stability  mean share of a role's nearest neighbours shared between samples
  family_share         share of nearest neighbours in the same role family (reference only)

Selection rule, agreed before the run: among combinations with
sample_ari >= 0.6, seed_ari >= 0.8, smallest_louvain_group >= 3 and
n_communities <= 30, pick the one with the most communities. Isolated
components count as communities but are exempt from the size rule, because no
parameter can merge them (decided after the first run, when every combination
had a two-skill island). Break ties by
neighbour stability. Keep the current settings if they tie on communities and
their neighbour stability is within the noise of the best.

The run appends one row per combination, so an interrupted run resumes where it
stopped.
"""

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from pcy import load_postings, run_pcy
from role_similarity import build_role_map
from skill_communities import build_skill_network, partition_skills
from validation import nearest_neighbours, neighbour_overlap

GRID = {
    "min_support": [0.001, 0.0025, 0.005],
    "min_lift": [1.2, 1.5, 2.0],
    "max_prevalence": [0.05, 0.10, 0.15],
    "skill_resolution": [1.0, 2.0, 3.0, 4.0],
}
CURRENT = {"min_support": 0.0025, "min_lift": 1.2, "max_prevalence": 0.10, "skill_resolution": 3.0}
LOUVAIN_SEEDS = [42, 1, 2, 3, 4]
RULE = {"sample_ari": 0.6, "seed_ari": 0.8, "smallest_community": 3, "max_communities": 30}
KEYS = list(GRID)


def smallest_louvain_group(graph, partition):
    """Smallest community that Louvain split off a larger connected part of the graph.

    A connected component with only a few skills, such as barber license and
    cosmetology license, has no link to anything else. Louvain cannot merge it
    at any resolution, so it is a separate skill set rather than a sign of an
    over-fine partition, and it does not count here.
    """
    components = {frozenset(component) for component in nx.connected_components(graph)}
    sizes = [
        len(members) for members in partition.groupby("community")["skill"].apply(frozenset)
        if members not in components
    ]
    return min(sizes) if sizes else np.inf


def _ari(first, second):
    shared = first.index.intersection(second.index)
    return adjusted_rand_score(first[shared], second[shared])


def evaluate(samples, pcy_results, families, min_lift, max_prevalence, skill_resolution):
    """Measure one combination on every sample."""
    runs = {}
    for seed, sample in samples.items():
        pairs, prevalence = pcy_results[seed]
        graph, _ = build_skill_network(pairs, prevalence, min_lift=min_lift, max_prevalence=max_prevalence)
        if graph.number_of_edges() == 0:
            return None
        partitions = {
            louvain_seed: partition_skills(graph, resolution=skill_resolution, seed=louvain_seed)
            for louvain_seed in LOUVAIN_SEEDS
        }
        reference = partitions[LOUVAIN_SEEDS[0]]
        labels = {s: p.set_index("skill")["community"] for s, p in partitions.items()}
        roles, profiles, _ = build_role_map(sample, reference)
        runs[seed] = {
            "labels": labels[LOUVAIN_SEEDS[0]],
            "seed_ari": np.median([_ari(labels[a], labels[b]) for a, b in combinations(LOUVAIN_SEEDS, 2)]),
            "n_communities": reference["community"].nunique(),
            "smallest": reference["community"].value_counts().min(),
            "smallest_louvain": smallest_louvain_group(graph, reference),
            "n_skills": len(reference),
            "modularity": nx.community.modularity(
                graph, reference.groupby("community")["skill"].apply(set), weight="edge_score",
            ),
            "neighbours": nearest_neighbours(profiles.loc[roles["in_map"]]),
        }

    pairs_of_runs = list(combinations(runs, 2))
    neighbours = [run["neighbours"] for run in runs.values()]
    same_family = [
        np.mean([families.get(n) == families.get(role) for n in found])
        for table in neighbours for role, found in table.items()
    ]
    return {
        "sample_ari": float(np.median([_ari(runs[a]["labels"], runs[b]["labels"]) for a, b in pairs_of_runs])),
        "seed_ari": float(np.median([run["seed_ari"] for run in runs.values()])),
        "n_communities": float(np.median([run["n_communities"] for run in runs.values()])),
        "smallest_community": int(min(run["smallest"] for run in runs.values())),
        "smallest_louvain_group": float(min(run["smallest_louvain"] for run in runs.values())),
        "n_skills": float(np.median([run["n_skills"] for run in runs.values()])),
        "modularity": float(np.median([run["modularity"] for run in runs.values()])),
        "neighbour_stability": float(np.mean([
            neighbour_overlap(runs[a]["neighbours"], runs[b]["neighbours"])[0] for a, b in pairs_of_runs
        ])),
        "neighbour_stability_range": float(np.ptp([
            neighbour_overlap(runs[a]["neighbours"], runs[b]["neighbours"])[0] for a, b in pairs_of_runs
        ])),
        "family_share": float(np.mean(same_family)),
    }


def select(results):
    """Apply the agreed selection rule and return a summary."""
    passing = results.loc[
        results["sample_ari"].ge(RULE["sample_ari"])
        & results["seed_ari"].ge(RULE["seed_ari"])
        & results["smallest_louvain_group"].ge(RULE["smallest_community"])
        & results["n_communities"].le(RULE["max_communities"])
    ]
    is_current = np.logical_and.reduce([results[key].eq(value) for key, value in CURRENT.items()])
    current = results.loc[is_current].iloc[0].to_dict() if is_current.any() else None
    summary = {"rule": RULE, "current": current, "passing": len(passing), "chosen": None}
    if passing.empty:
        return summary
    most = passing.loc[passing["n_communities"].eq(passing["n_communities"].max())]
    best = most.sort_values("neighbour_stability", ascending=False).iloc[0].to_dict()
    chosen, reason = best, "most communities, then highest neighbour stability"
    if current is not None and current["n_communities"] == best["n_communities"] and (
        current["sample_ari"] >= RULE["sample_ari"] and current["seed_ari"] >= RULE["seed_ari"]
        and current["smallest_louvain_group"] >= RULE["smallest_community"]
        and best["neighbour_stability"] - current["neighbour_stability"] <= current["neighbour_stability_range"]
    ):
        chosen, reason = current, "current settings tie with the best within noise"
    summary.update({"chosen": chosen, "reason": reason})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[2]
                        / "data" / "processed" / "linkedin_jobs_classified.csv")
    parser.add_argument("--output", type=Path, required=True, help="Directory for tuning.csv and selection.json.")
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[42, 7, 2024])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table_path = args.output / "tuning.csv"
    done = pd.read_csv(table_path) if table_path.exists() else pd.DataFrame(columns=KEYS)
    done_keys = set(map(tuple, done[KEYS].to_numpy().tolist()))

    eligible, _ = load_postings(args.input, sample_size=None)
    samples = {seed: eligible.sample(n=args.sample_size, random_state=seed) for seed in args.sample_seeds}
    del eligible
    families = (
        pd.concat(samples.values()).dropna(subset=["standardized_role"])
        .groupby("standardized_role")["role_family"].agg(lambda values: values.mode().iat[0])
        .to_dict()
    )

    for min_support in GRID["min_support"]:
        todo = [
            combo for combo in product([min_support], GRID["min_lift"], GRID["max_prevalence"], GRID["skill_resolution"])
            if combo not in done_keys
        ]
        if not todo:
            continue
        pcy_results = {}
        for seed, sample in samples.items():
            pairs, prevalence, _ = run_pcy(sample, min_support=min_support)
            pcy_results[seed] = (pairs, prevalence)
        for combo in todo:
            metrics = evaluate(samples, pcy_results, families, *combo[1:])
            if metrics is None:
                continue
            row = pd.DataFrame([{**dict(zip(KEYS, combo)), **metrics}])
            row.to_csv(table_path, mode="a", header=not table_path.exists(), index=False)
            print(", ".join(f"{k}={v}" for k, v in zip(KEYS, combo)),
                  f"-> {metrics['n_communities']:.0f} communities, sample ARI {metrics['sample_ari']:.2f}, "
                  f"seed ARI {metrics['seed_ari']:.2f}", flush=True)

    results = pd.read_csv(table_path)
    summary = select(results)
    (args.output / "selection.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
