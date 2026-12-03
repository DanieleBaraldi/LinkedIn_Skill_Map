"""
Build the interactive project website (skill_map.html) from the analysis outputs.

Usage (from the repository root):

    python src_small/visualization/build_website.py \
        --results  results/analysis/full \
        --role-salary  results/salary/role_salary.csv \
        [--community-salary results/salary/role_cluster_salary.csv] [--tuning data/sample] \
        [--raw-postings data/raw/small_dataset.csv] [--out src_small/visualization/skill_map.html]

Only --results and --role-salary are required. See README_website.md for the expected files and columns.
The page itself is a single HTML file with all data embedded, so it can be opened offline or put on GitHub Pages.
Group names come from community_labels.load_labels: generated from each group's top members, or the team's
names in docs/community_names.csv while they still match.
"""
import argparse
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src_big" / "analysis"))
from community_labels import load_labels  # noqa: E402
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
           "#bcbd22", "#393b79", "#e6ab02", "#006d5b", "#843c39", "#7b4173", "#a6cee3", "#fb9a99",
           "#b2df8a", "#cab2d6", "#fdbf6f", "#6b6ecf", "#e7969c", "#9edae5", "#c49c94", "#637939",
           "#ff1493", "#4d4d4d", "#00a087", "#b8860b", "#5f9ea0", "#9932cc"]


# ---------------------------------------------------------------- helpers
def read_csv(path, **kw):
    """Read a CSV and strip spaces from column names and text cells (some outputs are space-padded)."""
    df = pd.read_csv(path, skipinitialspace=True, **kw)
    df.columns = df.columns.str.strip()
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("string"):
            df[c] = df[c].astype("string").str.strip()
    return df


def pick(df, options, what, path):
    """Return the first column of df named in options, or stop with an error."""
    for o in options:
        if o in df.columns:
            return o
    sys.exit(f"Could not find the {what} column in {path}. Expected one of {options}, found {list(df.columns)}.")


def money(v):
    return f"${round(v / 1000):,}k"


def pct(v, digits=0):
    return f"{v * 100:.{digits}f}%"


def weighted_quantile(values, weights, q):
    """Quantile q of values, where each value counts in proportion to its weight."""
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights, dtype=float)[order]
    cw = np.cumsum(w) - 0.5 * w
    return float(np.interp(q * w.sum(), cw, v))


def layout(G, group, w_in, w_out, scaling, seed=42):
    """ForceAtlas2 on the largest component (links inside a community pull harder, so communities
    form visible groups); smaller components are placed in a ring around it. Coordinates in [0, 1000]."""
    for u, v in G.edges:
        G[u][v]["lw"] = w_in if group.get(u) == group.get(v) else w_out
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    main = G.subgraph(comps[0])
    if hasattr(nx, "forceatlas2_layout"):
        pos = nx.forceatlas2_layout(main, max_iter=1000, seed=seed, weight="lw", gravity=1.0, scaling_ratio=scaling)
    else:  # older networkx
        pos = nx.spring_layout(main, k=0.15, iterations=300, seed=seed, weight="lw")
    xy = np.array(list(pos.values()))
    lo, hi = np.percentile(xy, 1, axis=0), np.percentile(xy, 99, axis=0)
    small = comps[1:]
    inner = 0.82 if small else 1.0
    out = {}
    for n, p in pos.items():
        q = np.clip((np.asarray(p) - lo) / np.maximum(hi - lo, 1e-9), -0.02, 1.02)
        q = (1 - inner) / 2 + q * inner
        out[n] = [float(q[0] * 1000), float(q[1] * 1000)]
    for k, comp in enumerate(small):
        ang = 2 * np.pi * k / max(1, len(small)) + 0.4
        cx, cy = 500 + 470 * np.cos(ang), 500 + 470 * np.sin(ang)
        sub = nx.spring_layout(G.subgraph(comp), seed=seed, scale=18 + 6 * len(comp))
        for n, p in sub.items():
            out[n] = [float(cx + p[0]), float(cy + p[1])]
    return {n: [round(v[0], 1), round(v[1], 1)] for n, v in out.items()}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="Folder with run.json and the skill/role outputs")
    ap.add_argument("--role-salary", required=True, help="CSV with one row per role: role, postings, median salary")
    ap.add_argument("--community-salary", help="Optional CSV per role cluster: role_cluster (or community), postings, "
                                               "median_salary, p25_salary, p75_salary and optionally cluster_based_median")
    ap.add_argument("--tuning", help="Optional folder with PCY_support_tuning*.csv and PCY_bucket_tuning*.csv")
    ap.add_argument("--raw-postings", help="Optional small dataset csv (data/raw/small_dataset.csv), for the salary cleaning plot")
    ap.add_argument("--title-threshold", type=float, default=0.45,
                    help="Similarity threshold used to match salary postings to roles (for the method text)")
    ap.add_argument("--min-salary-postings", type=int, default=10,
                    help="Roles with fewer matched salary postings are shown without a salary")
    ap.add_argument("--template", default=str(HERE / "website_template.html"))
    ap.add_argument("--out", default=str(HERE / "skill_map.html"))
    a = ap.parse_args()

    R = Path(a.results)
    run = json.load(open(R / "run.json"))
    settings = run.get("settings", {})
    N = int(run["postings_used"])

    # Louvain renumbers groups on every run, so names are matched by top members, never by number.
    labels = load_labels(R)
    names = {kind: labels.query("kind == @source").set_index("id")["label"].to_dict()
             for kind, source in (("skill", "skill_community"), ("job", "role_cluster"))}
    team_names = bool(labels["named"].any())

    # ---------------- skills
    comm = read_csv(R / "skill_communities_specialized.csv")
    comm["community"] = comm["community"].astype(int)
    skill_comm = dict(zip(comm["skill"], comm["community"]))
    edges = read_csv(R / "skill_edges_specialized.csv")
    prevalence_path = R / "skill_prevalence.csv.gz"
    if not prevalence_path.exists():  # results written before the file was compressed
        prevalence_path = R / "skill_prevalence.csv"
    prev = read_csv(prevalence_path).set_index("skill")["prevalence"].astype(float)

    def skill_name(c):
        if c in names["skill"]:
            return names["skill"][c]
        top = comm[comm.community == c].nlargest(2, "prevalence")["skill"].tolist()
        return " · ".join(top)

    Gs = nx.from_pandas_edgelist(edges, "skill_1", "skill_2", edge_attr="edge_score")
    Gs.remove_nodes_from([n for n in list(Gs.nodes) if n not in skill_comm])
    pos_s = layout(Gs, skill_comm, w_in=1.0, w_out=0.35, scaling=6.0)
    skill_nodes = sorted(Gs.nodes)
    idx_s = {n: i for i, n in enumerate(skill_nodes)}
    skill_ids = sorted(comm.community.unique())
    skills = {
        "nodes": [{"id": n, "x": pos_s[n][0], "y": pos_s[n][1], "g": int(skill_comm[n]),
                   "p": round(float(prev.get(n, 0)), 5), "deg": Gs.degree(n)} for n in skill_nodes],
        "edges": [[idx_s[u], idx_s[v], round(float(d["edge_score"]), 2)] for u, v, d in Gs.edges(data=True)],
        "groups": [{"id": int(c), "name": skill_name(c), "color": PALETTE[i % len(PALETTE)],
                    "size": int((comm.community == c).sum())} for i, c in enumerate(skill_ids)],
    }
    comm_top = {int(c): g.nlargest(5, "prevalence")["skill"].tolist() for c, g in comm.groupby("community")}

    # ---------------- roles
    mem = read_csv(R / "role_cluster_membership.csv").rename(columns={"role_cluster": "community"})
    mem["community"] = mem["community"].astype(int)
    role_comm = dict(zip(mem["standardized_role"], mem["community"]))
    redges = read_csv(R / "role_similarity_edges.csv")
    diag = read_csv(R / "role_map_diagnostics.csv").set_index("standardized_role")
    prof = read_csv(R / "role_community_profiles.csv").set_index("standardized_role")
    prof.columns = [int(float(c)) for c in prof.columns]
    prof = prof.astype(float)

    rs_path = a.role_salary
    rs = read_csv(rs_path)
    rcol = pick(rs, ["role", "standardized_role", "matched_role"], "role", rs_path)
    ncol = pick(rs, ["postings", "n_postings", "n", "count", "n_matched"], "posting count", rs_path)
    mcol = pick(rs, ["median_salary", "median", "salary_median"], "median salary", rs_path)
    rs = rs.rename(columns={rcol: "role", ncol: "postings", mcol: "median_salary"}).set_index("role")
    rs["postings"] = pd.to_numeric(rs["postings"], errors="coerce").fillna(0)
    rs["median_salary"] = pd.to_numeric(rs["median_salary"], errors="coerce")

    def role_sal(r):
        if r in rs.index and rs.loc[r, "postings"] >= a.min_salary_postings and pd.notna(rs.loc[r, "median_salary"]):
            return round(float(rs.loc[r, "median_salary"]))
        return None

    def job_name(c):
        if c in names["job"]:
            return names["job"][c]
        members = [r for r, g in role_comm.items() if g == c]
        members.sort(key=lambda r: -float(diag.loc[r, "n_postings"]) if r in diag.index else 0)
        return " · ".join(members[:2])

    job_ids = sorted(mem.community.unique())
    job_color = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(job_ids)}
    Gr = nx.from_pandas_edgelist(redges, "role_a", "role_b", edge_attr="cosine_similarity")
    Gr.remove_nodes_from([n for n in list(Gr.nodes) if n not in role_comm])
    pos_r = layout(Gr, role_comm, w_in=1.5, w_out=0.3, scaling=8.0)
    role_nodes = sorted(Gr.nodes)
    idx_r = {n: i for i, n in enumerate(role_nodes)}
    shared_col = "shared_skills" if "shared_skills" in redges.columns else None
    roles = {
        "nodes": [{"id": n, "x": pos_r[n][0], "y": pos_r[n][1], "g": int(role_comm[n]),
                   "n": int(diag.loc[n, "n_postings"]) if n in diag.index else 0, "s": role_sal(n)} for n in role_nodes],
        "edges": [[idx_r[r.role_a], idx_r[r.role_b], round(float(r.cosine_similarity), 3),
                   str(getattr(r, shared_col)) if shared_col else ""]
                  for r in redges.itertuples() if r.role_a in idx_r and r.role_b in idx_r],
        "groups": [{"id": int(c), "name": job_name(c), "color": job_color[c],
                    "size": int((mem.community == c).sum())} for c in job_ids],
    }

    # ---------------- heatmap
    pin = prof.loc[prof.index.isin(role_comm)]
    heat = pin.assign(job=pin.index.map(role_comm)).groupby("job")[list(prof.columns)].mean()
    keep = [c for c in prof.columns if heat[c].max() >= 0.10]
    heatmap = {"rows": [job_name(j) for j in heat.index], "rowColors": [job_color[j] for j in heat.index],
               "cols": [skill_name(c) for c in keep],
               "values": [[round(float(heat.loc[j, c]), 3) for c in keep] for j in heat.index]}

    # ---------------- compass
    compass = {
        "roles": [{"name": r, "g": int(role_comm[r]), "s": role_sal(r),
                   "n": int(rs.loc[r, "postings"]) if r in rs.index else 0,
                   "p": [round(float(v), 4) for v in pin.loc[r]]} for r in pin.index],
        "skillGroups": [skill_name(c) for c in prof.columns],
        "groupTop": [comm_top.get(int(c), []) for c in prof.columns],
        "minPostings": a.min_salary_postings,
    }

    # ---------------- salaries per community
    has_m2 = False
    if a.community_salary:
        cs = read_csv(a.community_salary).rename(columns={"role_cluster": "community"})
        cs["community"] = cs["community"].astype(int)
        cs = cs.set_index("community")
        has_m2 = "cluster_based_median" in cs.columns
        salary_comm = [{"g": int(c), "name": job_name(c), "color": job_color.get(c, "#999"),
                        "n": int(r["postings"]), "med": round(float(r["median_salary"])),
                        "p25": round(float(r["p25_salary"])) if "p25_salary" in cs.columns else None,
                        "p75": round(float(r["p75_salary"])) if "p75_salary" in cs.columns else None,
                        "m2": round(float(r["cluster_based_median"])) if has_m2 and pd.notna(r["cluster_based_median"]) else None}
                       for c, r in cs.iterrows() if c in job_color]
        # role_cluster_salary.csv from salary.py gives quartiles of the role medians, not of postings.
        range_label = ("25th–75th percentile of role medians" if "roles_with_salary" in cs.columns
                       else "25th–75th percentile of postings")
    else:
        # Weighted by number of postings across the roles of each community
        salary_comm = []
        for c in job_ids:
            rr = rs[rs.index.isin([r for r, g in role_comm.items() if g == c]) & rs.median_salary.notna() & (rs.postings > 0)]
            if rr.empty:
                continue
            v, w = rr.median_salary.values, rr.postings.values
            salary_comm.append({"g": int(c), "name": job_name(c), "color": job_color[c], "n": int(w.sum()),
                                "med": round(weighted_quantile(v, w, 0.5)), "p25": round(weighted_quantile(v, w, 0.25)),
                                "p75": round(weighted_quantile(v, w, 0.75)), "m2": None})
        range_label = "25th–75th percentile of role medians, weighted by postings"

    rel = pin.loc[[r for r in pin.index if role_sal(r) is not None]]
    sal_series = pd.Series({r: role_sal(r) for r in rel.index}, dtype=float)
    skill_pay = []
    for c in prof.columns:
        rho = rel[c].corr(sal_series, method="spearman")
        if pd.notna(rho):
            skill_pay.append({"name": skill_name(c), "r": round(float(rho), 3)})
    skill_pay.sort(key=lambda d: -d["r"])

    # ---------------- cleaning (optional)
    cleaning = None
    n_salary_postings = None
    if a.raw_postings:
        raw = pd.read_csv(a.raw_postings, usecols=["normalized_salary", "pay_period"])
        raw = raw[raw.normalized_salary.notna() & (raw.normalized_salary > 0)]
        lg = np.log(raw.normalized_salary)
        lo_c, hi_c = float(np.exp(lg.mean() - 2 * lg.std())), float(np.exp(lg.mean() + 2 * lg.std()))
        bins = np.linspace(0, 9, 55)
        kept = raw.normalized_salary.between(lo_c, hi_c)
        hk, _ = np.histogram(np.log10(raw.normalized_salary[kept]), bins)
        hr, _ = np.histogram(np.log10(raw.normalized_salary[~kept].clip(1, 1e9)), bins)
        below, above = raw[raw.normalized_salary < lo_c], raw[raw.normalized_salary > hi_c]
        cleaning = {"bins": [round(float(b), 3) for b in bins], "kept": hk.tolist(), "removed": hr.tolist(),
                    "lo": round(lo_c), "hi": round(hi_c), "nKept": int(kept.sum()), "nRemoved": int((~kept).sum())}
        n_salary_postings = int(kept.sum())
        parts = [f"Salaries more than two standard deviations from the mean on a log scale were removed "
                 f"(cut-offs {money(lo_c)} and {money(hi_c)}): {int((~kept).sum()):,} of {len(raw):,} postings with pay."]
        if len(below):
            share_yearly = float((below.pay_period == "YEARLY").mean())
            parts.append(f"The {len(below):,} below the lower cut-off have a median \"yearly\" salary of "
                         f"${below.normalized_salary.median():,.0f}, and {pct(share_yearly)} are labelled yearly, "
                         f"so most are hourly wages with the wrong pay period.")
        if len(above):
            parts.append(f"{int((above.pay_period == 'HOURLY').sum())} of the {len(above):,} above the upper cut-off "
                         f"are labelled hourly but contain yearly amounts.")
        cleaning["caption"] = " ".join(parts)

    # ---------------- tuning (optional)
    support_tuning = bucket_tuning = None
    texts = {}
    if a.tuning:
        T = Path(a.tuning)
        st_files, bt_files = sorted(T.glob("PCY_support_tuning*.csv")), sorted(T.glob("PCY_bucket_tuning*.csv"))
        if st_files:
            st = read_csv(st_files[0]).astype(float)
            support_tuning = st[["min_support", "frequent_skills", "frequent_pairs", "candidate_pairs",
                                 "bucket_reduction_pct"]].to_dict("records")
            chosen = settings.get("min_support", float(st.min_support.median()))
            row = st.iloc[(st.min_support - chosen).abs().argmin()]
            texts["supportCap"] = (f"Lower support keeps more pairs but weakens the bucket filter. At {pct(row.min_support, 2)} "
                                   f"the bucket filter removes {pct(row.bucket_reduction_pct)} of candidate pair occurrences "
                                   f"while keeping {int(row.frequent_pairs):,} frequent pairs.")
        if bt_files:
            bt = read_csv(bt_files[0]).astype(float)
            bucket_tuning = bt[["n_buckets", "candidate_pairs", "frequent_pairs", "frequent_bucket_pct"]].to_dict("records")
            chosen_b = settings.get("buckets", int(bt.n_buckets.median()))
            rowb = bt.iloc[(bt.n_buckets - chosen_b).abs().argmin()]
            same = bt.frequent_pairs.nunique() == 1
            texts["bucketsCap"] = ((f"The frequent pairs are identical for every bucket count, so buckets only affect efficiency. "
                                    if same else "") +
                                   f"{int(rowb.n_buckets):,} buckets reduce the candidate pairs from {int(bt.candidate_pairs.max()):,} "
                                   f"to {int(rowb.candidate_pairs):,}.")

    # ---------------- resolution analysis
    resolutions = []
    for res in [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        parts = nx.community.louvain_communities(Gs, weight="edge_score", resolution=res, seed=42)
        resolutions.append({"res": res, "k": len(parts),
                            "q": round(float(nx.community.modularity(Gs, parts, weight="edge_score")), 3)})
    chosen_res = float(settings.get("skill_resolution", 1.0))
    best = max(resolutions, key=lambda d: d["q"])
    at = min(resolutions, key=lambda d: abs(d["res"] - chosen_res))
    texts["resCap"] = (f"Modularity is highest at resolution {best['res']:g} ({best['q']:.2f}, {best['k']} communities). "
                       f"The map uses resolution {chosen_res:g}, with modularity {at['q']:.2f} and {at['k']} communities "
                       f"in this analysis"
                       + (", trading some modularity for smaller, more specific communities." if at["q"] < best["q"] - 0.005 else "."))

    # ---------------- pairs
    pairs = read_csv(R / "frequent_skill_pairs.csv")
    pairs["pair"] = pairs.skill_1 + " + " + pairs.skill_2
    top_support = [{"pair": r.pair, "support": round(float(r.support), 4)} for r in pairs.nlargest(10, "support").itertuples()]
    min_lift_count = 50 if (pairs.pair_count >= 50).sum() >= 10 else int(pairs.pair_count.quantile(0.5))
    top_lift = [{"pair": r.pair, "lift": round(float(r.lift), 1)}
                for r in pairs[pairs.pair_count >= min_lift_count].nlargest(10, "lift").itertuples()]
    texts["liftCap"] = (f"Lift: how many times more often the pair appears than if the skills were independent "
                        f"(pairs with at least {min_lift_count} postings).")

    # ---------------- stats and texts
    matched = int(rs.postings.sum())
    sample_mode = run.get("mode", "sample") != "full" and N < int(run.get("eligible_rows", N))
    stats = {"eligible": int(run.get("eligible_rows", N)), "sample": N, "sampleMode": bool(sample_mode),
             "pairs": int(run.get("frequent_skill_pairs", len(pairs))),
             "skillCommunities": int(len(skill_ids)), "roles": int(len(role_comm)), "jobCommunities": int(len(job_ids)),
             "allRoles": int(len(prof)), "matchedPostings": matched, "salaryPostings": n_salary_postings,
             "support": float(settings.get("min_support", 0)), "buckets": int(settings.get("buckets", 0)),
             "resolution": chosen_res}

    sc = sorted(salary_comm, key=lambda d: -d["med"])
    findings = []
    if sc:
        findings.append([money(sc[0]["med"]), "Best paid role cluster",
                         f"{sc[0]['name']} has the highest median salary, {sc[0]['med'] / sc[-1]['med']:.1f} times that of "
                         f"{sc[-1]['name']} ({money(sc[-1]['med'])})."])
    if len(skill_pay) >= 5:
        findings.append([f"r = {skill_pay[0]['r']:.2f}", "Skills that pay",
                         f"Roles that ask more often for {skill_pay[0]['name']}, {skill_pay[1]['name']} and {skill_pay[2]['name']} "
                         f"tend to be the best paid; {skill_pay[-1]['name']} and {skill_pay[-2]['name']} go with the lowest pay."])
    # Example career move: a common role whose most similar role pays clearly more
    X = pin.to_numpy(float)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = Xn @ Xn.T
    names_list = list(pin.index)
    example = None
    for i in np.argsort([-(rs.loc[r, "postings"] if r in rs.index else 0) for r in names_list]):
        src = names_list[i]
        if role_sal(src) is None:
            continue
        for j in np.argsort(-S[i]):
            if j == i:
                continue
            tgt = names_list[j]
            if S[i, j] < 0.9:
                break
            if role_sal(tgt) is not None and role_sal(tgt) - role_sal(src) >= 5000:
                example = (src, tgt, float(S[i, j]), role_sal(tgt) - role_sal(src))
                break
        if example:
            break
    if example:
        findings.append([pct(example[2]), "Close neighbours",
                         f"A {example[0]} has a {pct(example[2])} similar skill profile to a {example[1]}, who earns about "
                         f"{money(example[3])} more. The Career Compass finds such moves for every role."])
    largest = sorted(skills["groups"], key=lambda g: -g["size"])[:3]
    findings.append([f"{len(skill_ids)} groups", "From thousands of skills to a map",
                     f"Louvain splits the skill network into communities; the largest are {largest[0]['name']}, "
                     f"{largest[1]['name']} and {largest[2]['name']}."])

    if sc:
        texts["salCommCap"] = (f"{sc[0]['name']} is the best paid role cluster (median {money(sc[0]['med'])}) and "
                               f"{sc[-1]['name']} the lowest paid ({money(sc[-1]['med'])}). Bars show the {range_label}.")
    texts["salRange"] = range_label
    m2 = [d for d in salary_comm if d.get("m2")]
    if len(m2) >= 3:
        a1, a2 = pd.Series([d["med"] for d in m2]), pd.Series([d["m2"] for d in m2])
        diffs = sorted(m2, key=lambda d: -abs(d["m2"] / d["med"] - 1))
        texts["agreeCap"] = (f"Points on the dashed line mean both methods give the same median. Rank correlation between the "
                             f"two methods: {a1.corr(a2, method='spearman'):.2f}. The largest gaps are {diffs[0]['name']} "
                             f"({diffs[0]['m2'] / diffs[0]['med'] - 1:+.0%}) and {diffs[1]['name']} "
                             f"({diffs[1]['m2'] / diffs[1]['med'] - 1:+.0%}). Hover a dot for its values.")

    sample_text = (f"a random sample of {N:,} of the {stats['eligible']:,} postings with skills" if sample_mode
                   else f"all {N:,} postings with skills")
    texts["pipeline"] = [
        ["Clean", f"Skill lists of {stats['eligible']:,} postings, normalized and filtered."],
        ["PCY", f"Frequent skill pairs at {pct(stats['support'], 2)} support with {stats['buckets']:,} buckets."],
        ["Louvain", f"{stats['skillCommunities']} skill communities at resolution {chosen_res:g}."],
        ["Roles", f"{stats['roles']} roles compared by skill profile, grouped into {stats['jobCommunities']} role clusters."],
        ["Salaries", f"{matched:,} postings with pay matched to the roles."],
    ]
    texts["methodSteps"] = [
        ["Clean the skill lists", "Skills were lower-cased, de-duplicated within each posting, mapped to common names "
                                  "(e.g. \"ms office\" to \"microsoft office\") and stripped of non-skills such as benefits. "
                                  "Postings with an extreme number of skills were dropped."],
        ["Standardize job titles", f"Job titles were mapped to {stats['allRoles']} standard roles with JobBERT sentence "
                                   f"embeddings, a method from outside the course: each title gets the role with the most "
                                   f"similar embedding."],
        ["Find frequent pairs with PCY", f"Each posting is a basket of skills. PCY counts single skills and hashes every pair "
                                         f"into {stats['buckets']:,} buckets in the first pass, then counts only pairs of "
                                         f"frequent skills that fall in frequent buckets. Support {pct(stats['support'], 2)} "
                                         f"on {sample_text} gave {stats['pairs']:,} frequent pairs."],
        ["Build the skill graph", f"Skills are nodes and frequent pairs edges, weighted by an edge score that combines pair "
                                  f"count and lift (minimum lift {settings.get('min_lift', '–')}). Skills in more than "
                                  f"{pct(float(settings.get('max_prevalence', 0.1)))} of postings are left out of this "
                                  f"specialized map."],
        ["Detect communities with Louvain", f"Louvain groups skills that are more connected to each other than to the rest, "
                                            f"giving {stats['skillCommunities']} communities at resolution {chosen_res:g}."],
        ["Compare roles", f"Each role with at least {settings.get('min_role_postings', '–')} postings gets a profile: the share "
                          f"of its postings with a skill from each community. Roles with cosine similarity of at least "
                          f"{settings.get('min_role_similarity', '–')} are linked, and Louvain groups them into "
                          f"{stats['jobCommunities']} role clusters."],
        ["Attach salaries", f"Postings with pay from a second LinkedIn dataset go through the same title classifier "
                            f"(JobBERT, similarity at least {a.title_threshold:g}); {matched:,} postings are matched to a "
                            f"role, and each role gets the median of its matched salaries."],
    ]
    texts["limits"] = [
        f"The skill map uses {sample_text}.",
        "Skills come from posting text and are normalized with a hand-made mapping, so some synonyms remain separate.",
        "Salaries come from a different, smaller dataset in which pay is only listed in some US states, and hourly pay is "
        "annualized as full time.",
        "Titles are matched to roles by embedding similarity, so ambiguous titles such as \"general manager\" may land in the "
        "wrong role.",
        "For very similar roles the skill gap can be small although the pay gap is large: the difference then comes from "
        "seniority, licences or degrees, which skill communities do not capture.",
        "A role's closest roles are indicative: on different samples of 100,000 postings, about half of a role's three "
        "nearest roles change. Role clusters are less stable still.",
    ] + (["Community names are our own interpretation of the skills and roles they contain."] if team_names else
         ["Communities are named after their two most common skills or roles."])
    texts["compassNote"] = (f"Salaries are medians of title-matched postings, and roles with fewer than "
                            f"{a.min_salary_postings} such postings are hidden from the chart. Similar roles are "
                            f"indicative: on different samples of postings, about half of a role's closest roles change. "
                            f"For very similar roles the "
                            f"skill gap is often small even when the pay gap is large: the difference then comes from "
                            f"seniority, licences or degrees, which skill communities do not capture.")
    texts["sampleWord"] = "sampled postings" if sample_mode else "postings"
    texts["statSample"] = (f"postings sampled from {stats['eligible'] / 1e6:.2f}M with skills" if sample_mode
                           else "postings with skills analysed")

    texts["maxPrev"] = pct(float(settings.get("max_prevalence", 0.1)))
    data = {"stats": stats, "skills": skills, "roles": roles, "heatmap": heatmap, "compass": compass,
            "salaryComm": salary_comm, "skillPay": skill_pay, "cleaning": cleaning, "supportTuning": support_tuning,
            "bucketTuning": bucket_tuning, "resolutions": resolutions, "topSupport": top_support, "topLift": top_lift,
            "findings": findings, "text": texts}

    def conv(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        raise TypeError(type(o))

    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=conv).replace("</", "<\\/")
    template = open(a.template, encoding="utf-8").read()
    open(a.out, "w", encoding="utf-8").write(template.replace("__DATA__", payload))

    # Overview to help naming the communities
    print(f"Saved {a.out}")
    print(f"{len(skill_nodes)} skills, {len(skills['edges'])} edges, {len(skill_ids)} skill communities; "
          f"{len(role_nodes)} roles, {len(job_ids)} role clusters; "
          f"{sum(r['s'] is not None for r in compass['roles'])} roles with salary")
    if not team_names:
        print("\nNo team names match these results, so groups are named after their top skills or roles.")
        print("To set names, add rows to docs/community_names.csv using the kind and top_members columns of")
        print(f"{R / 'community_labels.csv'} (see src_big/analysis/README_analysis.md).")


if __name__ == "__main__":
    main()
