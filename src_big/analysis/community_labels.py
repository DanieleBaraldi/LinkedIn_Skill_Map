"""Name skill communities and role clusters (docs/GLOSSARY.md, "Community label").

Louvain numbers groups differently in every run, so a name written for
"community 5" can end up on another group after a rerun. Each group is
therefore identified by its top members: its three most prevalent skills, or
its three roles with the most postings.

A group's label is generated from its two top members, to keep figures
readable. A name chosen by the team in docs/community_names.csv replaces it
only while the group has exactly the same three top members. A chosen name that
matches no group raises a warning instead of landing on the wrong group.

    python src_big/analysis/community_labels.py results/analysis/full

writes community_labels.csv next to the results, listing every group's
generated label and top members, ready to copy into docs/community_names.csv.
"""

import argparse
import warnings
from pathlib import Path

import pandas as pd

NAMES_PATH = Path(__file__).resolve().parents[2] / "docs" / "community_names.csv"
TOP_MEMBERS = 3
LABEL_MEMBERS = 2
SEPARATOR = " · "


def _signature(members):
    return SEPARATOR.join(sorted(members))


def generated_labels(results_dir):
    """Return one row per skill community and role cluster, with its generated label."""
    results_dir = Path(results_dir)
    skills = pd.read_csv(results_dir / "skill_communities_specialized.csv")
    rows = []
    for community, group in skills.groupby("community"):
        top = group.sort_values(["prevalence", "skill"], ascending=[False, True])["skill"].head(TOP_MEMBERS)
        rows.append(("skill_community", community, len(group), list(top)))

    clusters_path = results_dir / "role_cluster_membership.csv"
    if clusters_path.exists():
        clusters = pd.read_csv(clusters_path).merge(
            pd.read_csv(results_dir / "role_map_diagnostics.csv")[["standardized_role", "n_postings"]],
            on="standardized_role",
        )
        for cluster, group in clusters.groupby("role_cluster"):
            top = group.sort_values(["n_postings", "standardized_role"], ascending=[False, True])
            rows.append(("role_cluster", cluster, len(group), list(top["standardized_role"].head(TOP_MEMBERS))))

    return pd.DataFrame([
        {"kind": kind, "id": int(group_id), "size": size,
         "label": SEPARATOR.join(top[:LABEL_MEMBERS]), "top_members": _signature(top)}
        for kind, group_id, size, top in rows
    ])


def load_labels(results_dir, names_path=NAMES_PATH):
    """Return the label of every group: the team's name when it still matches, else the generated one.

    The result has columns kind, id, size, label, top_members and named.
    Use labels.query("kind == 'skill_community'").set_index("id")["label"]
    to map community IDs to labels.
    """
    labels = generated_labels(results_dir)
    labels["named"] = False
    names_path = Path(names_path)
    if not names_path.exists():
        return labels
    names = pd.read_csv(names_path).dropna(subset=["name"])
    matched = labels.merge(names, on=["kind", "top_members"], how="left")
    has_name = matched["name"].notna().to_numpy()
    labels.loc[has_name, "label"] = matched.loc[has_name, "name"].to_numpy()
    labels.loc[has_name, "named"] = True
    unused = names.merge(labels[["kind", "top_members"]], how="left", indicator=True)
    unused = unused.loc[unused["_merge"].eq("left_only"), "name"]
    if len(unused):
        warnings.warn(
            "These chosen names match no group in the current results, so generated labels are "
            f"used instead: {', '.join(unused)}. Update {names_path.name}.",
            stacklevel=2,
        )
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    labels = load_labels(args.results_dir)
    labels.to_csv(args.results_dir / "community_labels.csv", index=False)
    print(labels[["kind", "id", "size", "label"]].to_string(index=False))


if __name__ == "__main__":
    main()
