"""Construct the weighted skill graph and identify its Louvain communities."""

import networkx as nx
import pandas as pd


def build_skill_network(
    pairs, prevalence, *, min_lift=1.2, min_pair_count=25,
    max_prevalence=0.10, max_edges=1_500,
):
    """Filter PCY pairs and construct a graph weighted by their edge score.

    Use max_prevalence=None for the full graph including generic skills.
    Use max_edges=None to keep every qualifying edge.
    """
    edges = pairs.loc[(pairs["pair_count"] >= min_pair_count) & (pairs["lift"] >= min_lift)]
    if max_prevalence is not None:
        edges = edges.loc[
            (edges["skill_1"].map(prevalence) <= max_prevalence)
            & (edges["skill_2"].map(prevalence) <= max_prevalence)
        ]
    edges = edges.sort_values("edge_score", ascending=False)
    if max_edges is not None:
        edges = edges.head(max_edges)
    graph = nx.from_pandas_edgelist(
        edges, "skill_1", "skill_2", edge_attr=["pair_count", "support", "lift", "jaccard", "edge_score"],
    )
    nx.set_node_attributes(graph, {skill: float(prevalence[skill]) for skill in graph}, "prevalence")
    return graph, edges


def partition_skills(graph, *, resolution=3.0, seed=42):
    """Return one row per skill, with its community ID and sample prevalence."""
    if graph.number_of_edges():
        groups = nx.community.louvain_communities(
            graph, weight="edge_score", resolution=resolution, seed=seed,
        )
        groups = sorted(groups, key=len, reverse=True)
    else:
        groups = [{skill} for skill in graph]
    rows = [
        (community_id, skill, graph.nodes[skill]["prevalence"])
        for community_id, members in enumerate(groups)
        for skill in sorted(members)
    ]
    membership = pd.DataFrame(rows, columns=["community", "skill", "prevalence"])
    nx.set_node_attributes(graph, dict(zip(membership["skill"], membership["community"])), "community")
    return membership
