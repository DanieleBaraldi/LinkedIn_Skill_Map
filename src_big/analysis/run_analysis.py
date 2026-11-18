"""Run the PCY, skill-community and role-cluster stages from the terminal."""

import argparse
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import pandas as pd

from community_labels import load_labels
from pcy import load_postings, run_pcy
from role_clusters import cluster_roles
from role_similarity import build_role_map
from skill_communities import build_skill_network, partition_skills


DEFAULT_INPUT = (
    Path(__file__).resolve().parents[2] / "data" / "processed" / "linkedin_jobs_classified.csv"
)
COMPRESSED_TABLES = {"skill_prevalence"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, help="New directory for exports; omit for console summary only.")
    population = parser.add_mutually_exclusive_group()
    population.add_argument("--sample-size", type=int, default=10_000, help="Number of eligible postings to sample.")
    population.add_argument("--full", action="store_true", help="Use every eligible posting.")
    parser.add_argument("--stage", choices=["pcy", "skills", "roles"], default="roles", help="Last stage to run.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-support", type=float, default=0.0025)
    parser.add_argument("--buckets", type=int, default=250_000)
    parser.add_argument("--min-lift", type=float, default=1.2)
    parser.add_argument("--max-prevalence", type=float, default=0.10)
    parser.add_argument("--skill-resolution", type=float, default=3.0)
    parser.add_argument("--role-resolution", type=float, default=1.5)
    parser.add_argument(
        "--min-title-similarity", type=float, default=0.45,
        help="Postings whose title matched its role below this similarity are left out of role profiles.",
    )
    parser.add_argument("--min-role-postings", type=int, default=20)
    parser.add_argument("--min-role-coverage", type=float, default=0.25)
    parser.add_argument("--min-role-similarity", type=float, default=0.50)
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--family", help="Canonical role family for the optional within-family analysis.")
    args = parser.parse_args()
    if not 0 < args.min_support <= 1:
        parser.error("--min-support must be in (0, 1].")
    if not all(0 <= value <= 1 for value in (
        args.max_prevalence, args.min_title_similarity, args.min_role_coverage,
        args.min_role_similarity,
    )):
        parser.error("Prevalence, title similarity, role coverage and role similarity must be in [0, 1].")
    if min(args.sample_size, args.buckets, args.min_role_postings, args.neighbors) < 1:
        parser.error("Sample size, buckets, minimum counts and neighbors must be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("The seed must be in [0, 2**32).")
    if not (
        isfinite(args.min_lift) and args.min_lift > 1
        and isfinite(args.skill_resolution) and args.skill_resolution > 0
        and isfinite(args.role_resolution) and args.role_resolution > 0
    ):
        parser.error("Lift must be greater than 1 and resolutions must be positive.")
    if args.family and args.stage != "roles":
        parser.error("--family requires --stage roles.")
    if args.output and args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    return args


def write_results(destination, tables, graphs, manifest, family_figure):
    """Publish a complete run together, leaving no result directory on failure."""
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        for name, table in tables.items():
            # Every skill seen in the data: too large for GitHub uncompressed.
            suffix = ".csv.gz" if name in COMPRESSED_TABLES else ".csv"
            table.to_csv(staging / f"{name}{suffix}", index=False)
        for name, graph in graphs.items():
            nx.write_gexf(graph, staging / f"{name}.gexf")
        if family_figure is not None:
            family_figure.savefig(staging / "role_family.png", dpi=150, bbox_inches="tight")
        (staging / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)


def main():
    args = parse_args()
    sample_size = None if args.full else args.sample_size
    postings, input_counts = load_postings(
        args.input, sample_size=sample_size, seed=args.seed,
        min_title_similarity=args.min_title_similarity,
    )
    print(f"Using {len(postings):,} of {input_counts['eligible_rows']:,} eligible postings.", flush=True)
    pairs, prevalence, min_count = run_pcy(
        postings, min_support=args.min_support, n_buckets=args.buckets,
    )
    tables = {
        "frequent_skill_pairs": pairs,
        "skill_prevalence": pd.DataFrame(prevalence.items(), columns=["skill", "prevalence"])
        .sort_values(["prevalence", "skill"], ascending=[False, True], ignore_index=True),
    }
    graphs = {}
    family_figure = None
    settings = {key: value for key, value in vars(args).items() if key not in {"input", "output"}}
    settings["sample_size"] = sample_size
    manifest = {
        **input_counts,
        "input": str(args.input.resolve()),
        "mode": "full" if args.full else "sample",
        "postings_used": len(postings),
        "pcy_min_count": min_count,
        "frequent_skill_pairs": len(pairs),
        "settings": settings,
    }
    print(f"PCY: {len(pairs):,} frequent pairs (minimum count: {min_count:,}).", flush=True)

    if args.stage in {"skills", "roles"}:
        for label, max_prevalence in [("full", None), ("specialized", args.max_prevalence)]:
            graph, edges = build_skill_network(
                pairs, prevalence, min_lift=args.min_lift, max_prevalence=max_prevalence,
            )
            membership = partition_skills(graph, resolution=args.skill_resolution, seed=args.seed)
            n_groups = int(membership["community"].nunique())
            tables[f"skill_edges_{label}"] = edges
            tables[f"skill_communities_{label}"] = membership
            graphs[f"skill_graph_{label}"] = graph
            manifest[f"skill_communities_{label}"] = n_groups
            print(f"Skills ({label} graph): {n_groups:,} communities.", flush=True)

    if args.stage == "roles":
        skill_membership = tables["skill_communities_specialized"]
        if skill_membership.empty:
            raise SystemExit(
                "The specialized skill graph is empty. Run --stage skills to inspect the filters."
            )
        roles, profiles, edges = build_role_map(
            postings, skill_membership, min_postings=args.min_role_postings,
            min_coverage=args.min_role_coverage, min_similarity=args.min_role_similarity,
            neighbors=args.neighbors,
        )
        graph, membership, summaries = cluster_roles(
            roles, edges, resolution=args.role_resolution, seed=args.seed,
        )
        tables.update({
            "role_map_diagnostics": roles.reset_index(),
            "role_community_profiles": profiles.reset_index(),
            "role_similarity_edges": edges,
            "role_cluster_membership": membership,
            "role_cluster_summary": summaries,
        })
        graphs["role_graph"] = graph
        manifest["roles_in_map"] = len(membership)
        manifest["role_clusters"] = len(summaries)
        print(f"Roles: {len(membership):,} included in {len(summaries):,} role clusters.", flush=True)

        if args.family:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            from role_family_analysis import analyze_role_family

            family = analyze_role_family(profiles, roles, postings, args.family)
            tables.update({
                "family_roles": family["role_details"].reset_index(),
                "family_external_neighbors": family["external_neighbors"],
                "nearby_families": family["nearby_families"].reset_index(),
                "family_skill_differences_pp": family["community_differences_pp"].reset_index(),
            })
            family_figure = family["figure"]
            plt.close(family_figure)
            print(f"Closest families to {args.family!r}:")
            print(family["nearby_families"].head(5).round(3).to_string())

    if args.output:
        write_results(args.output, tables, graphs, manifest, family_figure)
        if args.stage == "roles":
            load_labels(args.output).to_csv(args.output / "community_labels.csv", index=False)
        print(f"Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
