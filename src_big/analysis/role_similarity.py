"""Build a role similarity map from an existing Louvain skill partition."""

import numpy as np
import pandas as pd


def analyze_job_communities(postings, communities, *, min_postings=20, top_n=5):
    """Analizza la presenza delle community Louvain nei diversi ruoli.

    Restituisce una tabella per coppia ruolo/community osservata. Ogni annuncio
    conta una sola volta per community; puo appartenere a piu community.
    `prevalence` usa tutti gli annunci del ruolo come denominatore, mentre
    `lift` confronta questa quota con quella dell'intero campione valido,
    inclusi i ruoli sotto `min_postings`. `top_skills` riporta le skill della
    community piu frequenti negli annunci del ruolo, con i rispettivi conteggi.
    Gli ID delle community restano quelli della partizione ricevuta.
    """
    for name, value in (("min_postings", min_postings), ("top_n", top_n)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    required = {"job_link", "standardized_role", "skills_pcy"}
    if not required.issubset(postings.columns):
        raise ValueError(f"Missing posting columns: {sorted(required - set(postings.columns))}")
    if not {"skill", "community"}.issubset(communities.columns):
        raise ValueError("Expected skill and community columns.")
    partition = communities[["skill", "community"]]
    if partition.empty or partition.isna().any().any() or partition["skill"].duplicated().any():
        raise ValueError("Expected a non-empty partition with one community per skill and no nulls.")

    jobs = postings[list(sorted(required))].dropna(
        subset=["job_link", "standardized_role"]
    ).copy()
    if not jobs["skills_pcy"].map(lambda basket: isinstance(basket, (list, tuple, set))).all():
        raise ValueError("skills_pcy must contain parsed skill lists, tuples or sets.")
    # Keep the most complete basket when a posting occurs more than once.
    jobs["_basket_size"] = jobs["skills_pcy"].map(len)
    jobs = jobs.sort_values("_basket_size", ascending=False, kind="stable").drop_duplicates("job_link")
    role_counts = jobs.groupby("standardized_role").size()
    hits = jobs.explode("skills_pcy").rename(columns={"skills_pcy": "skill"})
    hits = hits.merge(partition, on="skill", how="inner", validate="many_to_one")
    hits = hits.drop_duplicates(["job_link", "skill"])
    group_keys = ["standardized_role", "community"]
    result = hits.groupby(group_keys)["job_link"].nunique().rename("n_community_postings").reset_index()
    result["n_postings"] = result["standardized_role"].map(role_counts)
    result["prevalence"] = result["n_community_postings"] / result["n_postings"]
    baseline = hits.groupby("community")["job_link"].nunique() / len(jobs) if len(jobs) else pd.Series(dtype=float)
    result["sample_prevalence"] = result["community"].map(baseline)
    result["lift"] = result["prevalence"] / result["sample_prevalence"]
    covered = hits.groupby("standardized_role")["job_link"].nunique()
    result["coverage"] = result["standardized_role"].map(covered) / result["n_postings"]

    skill_counts = hits.groupby(group_keys + ["skill"])["job_link"].nunique().rename("count").reset_index()
    skill_counts = skill_counts.sort_values(
        ["count", "skill"], ascending=[False, True], kind="stable"
    ).groupby(group_keys, sort=False).head(top_n)
    skill_counts["label"] = skill_counts["skill"] + " (" + skill_counts["count"].astype(str) + ")"
    top_skills = skill_counts.groupby(group_keys)["label"].agg("; ".join).rename("top_skills")
    result = result.merge(top_skills.reset_index(), on=group_keys, how="left")
    return result.loc[result["n_postings"].ge(min_postings)].sort_values(
        ["standardized_role", "prevalence", "lift", "community"],
        ascending=[True, False, False, True], ignore_index=True,
    )


def build_role_map(
    postings, communities, *, min_postings=20, min_coverage=0.25,
    min_similarity=0.5, neighbors=3,
):
    """Return role diagnostics, community prevalence, and undirected edges.

    Community prevalence is the fraction of a role's postings containing at
    least one skill in the community. Coverage counts any mapped skill.
    """
    skill_to_community = communities.set_index("skill")["community"]
    if skill_to_community.empty or not skill_to_community.index.is_unique:
        raise ValueError("Expected a non-empty partition with one community per skill.")

    jobs = postings[["job_link", "standardized_role", "skills_pcy"]].dropna(
        subset=["job_link", "standardized_role"]
    ).copy()
    # If a posting appears twice, keep its most complete cleaned basket.
    jobs["_basket_size"] = jobs["skills_pcy"].str.len()
    jobs = jobs.sort_values("_basket_size", ascending=False, kind="stable")
    jobs = jobs.drop_duplicates("job_link")
    counts = jobs.groupby("standardized_role").size().rename("n_postings")

    hits = jobs.explode("skills_pcy").rename(columns={"skills_pcy": "skill"})
    hits["community"] = hits["skill"].map(skill_to_community)
    hits = hits.dropna(subset=["community"])
    covered = hits.groupby("standardized_role")["job_link"].nunique()
    roles = counts.to_frame().join(covered.rename("n_covered")).fillna({"n_covered": 0})
    roles["n_covered"] = roles["n_covered"].astype(int)
    roles["coverage"] = roles["n_covered"] / roles["n_postings"]
    roles["in_map"] = (
        roles["n_postings"].ge(min_postings)
        & roles["n_covered"].gt(0)
        & roles["coverage"].ge(min_coverage)
    )

    community_ids = sorted(communities["community"].unique())
    community_counts = (
        hits.groupby(["standardized_role", "community"])["job_link"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(index=roles.index, columns=community_ids, fill_value=0)
    )
    profiles = community_counts.div(counts, axis=0)
    profiles.columns.name = "community"
    mapped_profiles = profiles.loc[roles["in_map"]]
    vectors = mapped_profiles.to_numpy(dtype=float)
    unit_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = np.clip(unit_vectors @ unit_vectors.T, 0, 1)
    role_names = mapped_profiles.index

    # The union of each role's nearest-neighbor selections keeps edges undirected.
    pairs = set()
    for i, scores in enumerate(similarity):
        candidates = [
            j for j in np.argsort(-scores, kind="stable")
            if i != j and scores[j] > 0 and scores[j] >= min_similarity
        ]
        pairs.update(tuple(sorted((i, j))) for j in candidates[:neighbors])

    skill_counts = (
        hits.groupby(["standardized_role", "skill"])["job_link"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(role_names, fill_value=0)
    )
    skill_rates = skill_counts.div(counts.reindex(role_names), axis=0)
    edges = []
    for i, j in sorted(pairs, key=lambda pair: (-similarity[pair], pair)):
        role_a, role_b = role_names[i], role_names[j]
        contribution = (unit_vectors[i] * unit_vectors[j])
        top_communities = np.argsort(-contribution, kind="stable")[:3]
        shared_rates = skill_rates.loc[role_a].combine(skill_rates.loc[role_b], min)
        shared_skills = shared_rates[shared_rates > 0].nlargest(5).index
        edges.append({
            "role_a": role_a,
            "role_b": role_b,
            "cosine_similarity": similarity[i, j],
            "top_community_ids": " | ".join(
                str(community_ids[k]) for k in top_communities if contribution[k] > 0
            ),
            "shared_skills": " | ".join(shared_skills),
        })

    return roles, profiles, pd.DataFrame(edges, columns=[
        "role_a", "role_b", "cosine_similarity", "top_community_ids", "shared_skills",
    ])
