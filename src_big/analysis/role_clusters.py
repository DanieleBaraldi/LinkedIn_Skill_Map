"""Build the role graph and group its roles into role clusters with Louvain."""

from collections import Counter

import networkx as nx
import pandas as pd


def cluster_roles(role_summary, role_edges, *, resolution=1.5, seed=42):
    """Return the graph, a role-to-cluster table and one summary per role cluster."""
    graph = nx.from_pandas_edgelist(
        role_edges, "role_a", "role_b",
        edge_attr=["cosine_similarity", "top_community_ids", "shared_skills"],
    )
    eligible = role_summary.loc[role_summary["in_map"]]
    for role, values in eligible.iterrows():
        graph.add_node(role, n_postings=int(values["n_postings"]), coverage=float(values["coverage"]))
    if graph.number_of_edges():
        groups = nx.community.louvain_communities(
            graph, weight="cosine_similarity", resolution=resolution, seed=seed,
        )
        for _, _, attrs in graph.edges(data=True):
            attrs["weight"] = float(attrs["cosine_similarity"])
    else:
        groups = [{role} for role in graph]

    assignments = []
    rows = []
    for cluster_id, members in enumerate(sorted(groups, key=lambda group: (-len(group), min(group)))):
        assignments.extend((role, cluster_id) for role in sorted(members))
        internal = graph.subgraph(members)
        internal_weight = internal.size(weight="cosine_similarity")
        external_weight = sum(
            attrs["cosine_similarity"]
            for _, _, attrs in nx.edge_boundary(graph, members, data=True)
        )
        # internal_weight_share: how much of the cluster's link weight stays inside it.
        total_weight = internal_weight + external_weight
        role_strength = sorted(
            internal.degree(weight="cosine_similarity"), key=lambda item: (-item[1], item[0]),
        )
        skills = Counter()
        for _, _, attrs in internal.edges(data=True):
            skills.update({skill.strip() for skill in attrs["shared_skills"].split("|") if skill.strip()})
        ranked_skills = sorted(skills.items(), key=lambda item: (-item[1], item[0]))
        rows.append((
            cluster_id, len(members), internal.number_of_edges(),
            internal_weight / total_weight if total_weight else None,
            " | ".join(role for role, _ in role_strength[:5]),
            " | ".join(skill for skill, _ in ranked_skills[:5]),
        ))

    membership = pd.DataFrame(assignments, columns=["standardized_role", "role_cluster"])
    nx.set_node_attributes(
        graph, dict(zip(membership["standardized_role"], membership["role_cluster"])), "role_cluster",
    )
    summary = pd.DataFrame(rows, columns=[
        "role_cluster", "n_roles", "n_internal_edges", "internal_weight_share",
        "top_roles", "top_shared_skills",
    ])
    return graph, membership, summary
