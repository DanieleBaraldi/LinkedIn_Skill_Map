"""Compare Louvain-based role profiles within and across canonical role families."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _unit_rows(profiles):
    """Normalize nonzero rows for cosine comparisons."""
    values = profiles.to_numpy(dtype=float)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def analyze_role_family(
    role_profiles, role_summary, postings, family, *, top_n=3,
):
    """Return a figure and tables for an existing role_family.

    Uses the same eligible roles as the role map. Family averages are
    weighted by distinct posting counts. The benchmark for an individual
    role excludes that role's postings.
    """
    eligible = role_summary.loc[role_summary["in_map"], "n_postings"]
    profiles = role_profiles.loc[eligible.index].sort_index()
    counts = eligible.reindex(profiles.index)
    lookup = postings.loc[
        postings["standardized_role"].isin(profiles.index),
        ["standardized_role", "role_family"],
    ].dropna().drop_duplicates().set_index("standardized_role")["role_family"]
    if not lookup.index.is_unique:
        raise ValueError("An eligible role is assigned to multiple role families.")
    families = lookup.reindex(profiles.index)
    if families.isna().any():
        raise ValueError("An eligible role is missing its role_family.")
    own_roles = families.index[families.eq(family)]
    if own_roles.empty:
        available = ", ".join(sorted(families.unique()))
        raise ValueError(f"No eligible roles for {family!r}. Available families: {available}")

    weighted_profiles = profiles.mul(counts, axis=0)
    family_totals = weighted_profiles.groupby(families).sum()
    family_counts = counts.groupby(families).sum()
    family_profiles = family_totals.div(family_counts, axis=0)

    unit = pd.DataFrame(_unit_rows(profiles), index=profiles.index, columns=profiles.columns)
    own_similarity = (unit.loc[own_roles] @ unit.loc[own_roles].T).clip(0, 1)
    outside = families.index[~families.eq(family)]
    cross_similarity = (unit.loc[own_roles] @ unit.loc[outside].T).clip(0, 1)
    neighbors = (
        cross_similarity.rename_axis(index="role", columns="external_role")
        .stack().rename("cosine_similarity").reset_index()
        .sort_values(["role", "cosine_similarity", "external_role"], ascending=[True, False, True])
        .groupby("role", sort=False).head(top_n)
        .reset_index(drop=True)
    )
    neighbors.insert(2, "external_family", neighbors["external_role"].map(families))

    family_unit = pd.DataFrame(
        _unit_rows(family_profiles), index=family_profiles.index, columns=profiles.columns,
    )
    nearby_families = (
        (family_unit @ family_unit.loc[family]).clip(0, 1).drop(family)
        .rename("cosine_similarity").to_frame()
        .join(family_counts.rename("n_postings"))
        .sort_values("cosine_similarity", ascending=False, kind="stable")
    )

    peer_counts = family_counts.loc[family] - counts.loc[own_roles]
    peer_profiles = (
        weighted_profiles.loc[own_roles].rsub(family_totals.loc[family], axis="columns")
        .div(peer_counts.replace(0, np.nan), axis=0)
    )
    differences_pp = 100 * (profiles.loc[own_roles] - peer_profiles)
    own_family_similarity = (
        unit.loc[own_roles].mul(peer_profiles)
        .sum(axis=1, min_count=1)
        .div(np.sqrt(peer_profiles.pow(2).sum(axis=1, min_count=1)))
        .clip(0, 1)
    )
    role_details = counts.loc[own_roles].to_frame().join(
        own_family_similarity.rename("cosine_to_family_peers")
    )

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(15, max(4, 2 + 0.32 * len(own_roles))), layout="constrained",
    )
    fig.suptitle(f"{family}: roles and skill-community profiles")
    labels = [f"{role} ({counts.loc[role]})" for role in own_roles]
    image = left.imshow(own_similarity, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    left.set_title("Role-to-role cosine similarity")
    left.set_xticks(range(len(own_roles)), own_roles, rotation=60, ha="right")
    left.set_yticks(range(len(own_roles)), labels)
    fig.colorbar(image, ax=left, label="Cosine similarity")

    if len(own_roles) > 1:
        limit = max(1, np.abs(differences_pp.to_numpy()).max())
        image = right.imshow(differences_pp, vmin=-limit, vmax=limit, cmap="RdBu_r", aspect="auto")
        right.set_title("Role minus other roles in its family")
        right.set_xticks(range(len(profiles.columns)), profiles.columns, rotation=60, ha="right")
        right.set_yticks(range(len(own_roles)), labels)
        right.set_xlabel("Louvain skill community ID")
        fig.colorbar(image, ax=right, label="Percentage points")
    else:
        right.text(
            0.5, 0.5, "Only one eligible role in this family.",
            ha="center", va="center", transform=right.transAxes,
        )
        right.set_axis_off()

    return {
        "figure": fig,
        "role_details": role_details,
        "external_neighbors": neighbors,
        "nearby_families": nearby_families,
        "community_differences_pp": differences_pp,
    }
