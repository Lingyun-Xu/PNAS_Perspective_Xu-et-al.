#!/usr/bin/env python3
"""Plant-vs-other-group and among-plant-proteome statistics for the revision analyses (runs on the analysis server).

For each per-protein measure:
  * Kruskal-Wallis across the seven groups, with epsilon^2 = H / (n - 1)
  * Viridiplantae vs each other group: medians, Cliff's delta (from Mann-Whitney U), Holm-adjusted p
  * among the four plant proteomes (Arabidopsis, soybean, rice, maize): Kruskal-Wallis, epsilon^2,
    pairwise Dunn tests (tie-corrected, Holm) and Cliff's delta
For each correlation: Spearman rho with 95% CI (Fisher z, SE = 1.06 / sqrt(n - 3)) per group and per plant
proteome; z-test of plants vs each group (Holm); Cochran's Q heterogeneity test among the four plants.
Composition tables: chi-square tests (homolog classes; GenEra balanced sample).
Outputs: /path/to/server_data/pdb3825/stats_out/*.tsv
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency, kruskal, mannwhitneyu, norm, rankdata, spearmanr

OUT = Path("/path/to/server_data/pdb3825/stats_out")
GROUPS = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Parasitic worms", "Viridiplantae"]
PLANTS = {"Arabidopsis thaliana": "Arabidopsis", "Glycine max": "soybean",
          "Oryza sativa subsp. japonica": "rice", "Zea mays": "maize"}


def norm_group(s):
    return s.replace({"Parasitic Worms": "Parasitic worms"})


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def cliff(a, b):
    u = mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue


def dunn(groups):
    names = list(groups)
    allv = np.concatenate([groups[k] for k in names])
    ranks = rankdata(allv)
    n = len(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12 * (n - 1))
    pos, mr, sz = 0, {}, {}
    for k in names:
        m = len(groups[k])
        mr[k], sz[k] = ranks[pos:pos + m].mean(), m
        pos += m
    rows = []
    for a, b in combinations(names, 2):
        z = (mr[a] - mr[b]) / np.sqrt((n * (n + 1) / 12 - tie) * (1 / sz[a] + 1 / sz[b]))
        d, _ = cliff(groups[a], groups[b])
        rows.append({"a": a, "b": b, "median_a": np.median(groups[a]), "median_b": np.median(groups[b]),
                     "dunn_z": z, "p": 2 * norm.sf(abs(z)), "cliffs_delta_a_vs_b": d})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


def compare(df, value, group_col, label):
    """Group tests + plants-vs-others + among-plant tests for one measure."""
    d = df[[value, group_col, "plant"]].dropna(subset=[value, group_col])
    groups = {g: d.loc[d[group_col].eq(g), value].to_numpy(float) for g in GROUPS if d[group_col].eq(g).sum() >= 10}
    h = kruskal(*groups.values())
    n = sum(len(v) for v in groups.values())
    rows = [{"measure": label, "comparison": "Kruskal-Wallis across groups", "n": n, "statistic": h.statistic,
             "effect": h.statistic / (n - 1), "effect_name": "epsilon^2", "p": h.pvalue}]
    pl = groups.get("Viridiplantae")
    vs = []
    for g, v in groups.items():
        if g == "Viridiplantae":
            continue
        dlt, p = cliff(pl, v)
        vs.append({"measure": label, "comparison": f"Viridiplantae vs {g}", "n": len(pl) + len(v),
                   "median_plants": np.median(pl), "median_other": np.median(v), "effect": dlt,
                   "effect_name": "Cliff's delta (plants vs other)", "p": p})
    vs = pd.DataFrame(vs)
    vs["p_holm"] = holm(vs.p)
    pg = {PLANTS[o]: d.loc[d.plant.eq(o), value].to_numpy(float) for o in PLANTS if d.plant.eq(o).sum() >= 10}
    among = None
    if len(pg) >= 2:
        h2 = kruskal(*pg.values())
        n2 = sum(len(v) for v in pg.values())
        rows.append({"measure": label, "comparison": "Kruskal-Wallis among plant proteomes", "n": n2,
                     "statistic": h2.statistic, "effect": h2.statistic / (n2 - 1), "effect_name": "epsilon^2",
                     "p": h2.pvalue, **{f"median_{k}": np.median(v) for k, v in pg.items()}})
        among = dunn(pg).assign(measure=label)
    return pd.concat([pd.DataFrame(rows), vs], ignore_index=True), among


def rho_ci(x, y):
    r, p = spearmanr(x, y)
    n = len(x)
    z, se = np.arctanh(r), 1.06 / np.sqrt(n - 3)
    return r, p, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), z, se, n


def correlations(df, x, y, group_col, label):
    rows = []
    stats = {}
    for g in GROUPS:
        s = df[df[group_col].eq(g)][[x, y]].dropna()
        if len(s) >= 30:
            r, p, lo, hi, z, se, n = rho_ci(s[x], s[y])
            stats[g] = (z, se)
            rows.append({"measure": label, "subset": g, "n": n, "rho": r, "ci_low": lo, "ci_high": hi, "p": p})
    zs = []
    for g, (z, se) in stats.items():
        if g != "Viridiplantae" and "Viridiplantae" in stats:
            zp, sp = stats["Viridiplantae"]
            zz = (zp - z) / np.sqrt(sp ** 2 + se ** 2)
            zs.append({"measure": label, "subset": f"Viridiplantae vs {g} (Fisher z)", "statistic": zz,
                       "p": 2 * norm.sf(abs(zz))})
    pstats = {}
    for o, short in PLANTS.items():
        s = df[df.plant.eq(o)][[x, y]].dropna()
        if len(s) >= 30:
            r, p, lo, hi, z, se, n = rho_ci(s[x], s[y])
            pstats[short] = (z, se)
            rows.append({"measure": label, "subset": f"plant: {short}", "n": n, "rho": r, "ci_low": lo, "ci_high": hi, "p": p})
    if len(pstats) >= 2:
        w = np.array([1 / se ** 2 for _, se in pstats.values()])
        zz = np.array([z for z, _ in pstats.values()])
        q = float((w * (zz - (w * zz).sum() / w.sum()) ** 2).sum())
        zs.append({"measure": label, "subset": "heterogeneity among plant proteomes (Cochran Q)", "statistic": q,
                   "p": chi2.sf(q, len(pstats) - 1)})
    zs = pd.DataFrame(zs)
    if len(zs):
        mask = zs.subset.str.contains("Fisher z")
        zs.loc[mask, "p_holm"] = holm(zs.loc[mask, "p"])
    return pd.concat([pd.DataFrame(rows), zs], ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    neff = pd.read_parquet("/path/to/server_data/neff_v6/merged_neff.parquet",
                           columns=["db_accession", "tax_group7", "plddt_global", "msa_raw_depth", "neff", "neff_per_len", "source"])
    neff["tax_group7"] = norm_group(neff.tax_group7)
    meta = pd.read_csv("/path/to/server_data/conservation/query_meta.tsv", sep="\t", usecols=["db_accession", "organism_scientific"])
    org = dict(zip(meta.db_accession.astype(str), meta.organism_scientific))
    neff["organism"] = neff.db_accession.astype(str).map(org)
    neff["plant"] = neff.organism.where(neff.organism.isin(PLANTS))
    neff["log10_neff"] = np.log10(neff.neff + 1)
    neff["log10_depth"] = np.log10(neff.msa_raw_depth.astype(float) + 1)
    group_tables, among_tables, corr_tables = [], [], []
    for col, label in (("plddt_global", "Global pLDDT (AFDB v6, merged set)"), ("log10_depth", "log10 AFDB MSA depth"),
                       ("log10_neff", "log10 Neff (OpenProteinSet)"), ("neff_per_len", "Neff per residue")):
        g, a = compare(neff, col, "tax_group7", label)
        group_tables.append(g)
        if a is not None:
            among_tables.append(a)
    corr_tables.append(correlations(neff, "log10_neff", "plddt_global", "tax_group7", "pLDDT vs log10 Neff"))
    corr_tables.append(correlations(neff, "log10_depth", "plddt_global", "tax_group7", "pLDDT vs log10 MSA depth"))

    dis = pd.read_parquet("/path/to/server_data/disorder/results/merged_per_protein.parquet",
                          columns=["db_accession", "organism_scientific", "frac_disordered", "plddt_ordered", "plddt_global", "afdb_entry_id"])
    grp = dict(zip(neff.db_accession.astype(str), neff.tax_group7))
    dis["tax_group7"] = dis.db_accession.astype(str).map(grp)
    dis["plant"] = dis.organism_scientific.where(dis.organism_scientific.isin(PLANTS))
    for col, label in (("frac_disordered", "Disordered fraction (AIUPred)"), ("plddt_ordered", "Ordered-residue pLDDT")):
        g, a = compare(dis, col, "tax_group7", label)
        group_tables.append(g)
        if a is not None:
            among_tables.append(a)
    corr_tables.append(correlations(dis, "frac_disordered", "plddt_global", "tax_group7", "pLDDT vs disordered fraction"))

    ld = pd.read_csv("/path/to/server_data/sifts_accuracy/lddt/lddt_primary.tsv", sep="\t")
    ld = ld[ld.status.eq("ok")].copy()
    ld["tax_group7"] = norm_group(ld.tax_group7)
    ld["organism"] = ld.db_accession.astype(str).map(org)
    ld["plant"] = ld.organism.where(ld.organism.isin(PLANTS))
    ld["abs_error"] = (ld.plddt_mapped / 100 - ld.lddt_ca).abs()
    for col, label in (("lddt_ca", "lDDT-Calpha vs post-2018 experimental structure"),
                       ("abs_error", "|mapped pLDDT/100 - lDDT-Calpha|")):
        g, a = compare(ld, col, "tax_group7", label)
        group_tables.append(g)
        if a is not None:
            among_tables.append(a)
    corr_tables.append(correlations(ld, "plddt_mapped", "lddt_ca", "tax_group7", "mapped pLDDT vs lDDT-Calpha"))

    hashes = pd.read_csv("/path/to/server_data/esm_atlas_plddt/hashes.tsv", sep="\t", usecols=["db_accession", "tax_group7", "plddt_global", "sequence_hash"])
    sc = [json.loads(line) for line in open("/path/to/server_data/esm_atlas_plddt/scores_precise.jsonl")]
    sc = pd.DataFrame(sc)[["sequence_hash", "mean_plddt"]].dropna().drop_duplicates("sequence_hash")
    es = hashes.merge(sc, on="sequence_hash", how="inner")
    es["esmfold_plddt"] = es.mean_plddt * 100
    es["af2_minus_esmfold"] = es.plddt_global - es.esmfold_plddt
    es["tax_group7"] = norm_group(es.tax_group7)
    es["organism"] = es.db_accession.astype(str).map(org)
    es["plant"] = es.organism.where(es.organism.isin(PLANTS))
    for col, label in (("esmfold_plddt", "ESMFold pLDDT (ESM Atlas)"), ("af2_minus_esmfold", "AF2 - ESMFold pLDDT")):
        g, a = compare(es, col, "tax_group7", label)
        group_tables.append(g)
        if a is not None:
            among_tables.append(a)
    corr_tables.append(correlations(es, "plddt_global", "esmfold_plddt", "tax_group7", "AF2 vs ESMFold pLDDT"))

    ps = pd.read_parquet("/path/to/server_data/conservation/panel_strata.parquet",
                         columns=["db_accession", "tax_group7", "plddt_global", "organism_scientific", "panel_bin"])
    ps["tax_group7"] = norm_group(ps.tax_group7)
    comp = []
    tab = pd.crosstab(ps.tax_group7, ps.panel_bin).loc[[g for g in ("Viridiplantae", "Animalia", "Fungi") if g in set(ps.tax_group7)]]
    c2, p, dof, _ = chi2_contingency(tab)
    comp.append({"test": "homolog-class composition, plants vs animals vs fungi", "chi2": c2, "dof": dof, "p": p,
                 "cramers_v": np.sqrt(c2 / (tab.values.sum() * (min(tab.shape) - 1)))})
    pp = ps[ps.organism_scientific.isin(PLANTS)]
    tab2 = pd.crosstab(pp.organism_scientific.map(PLANTS), pp.panel_bin)
    c2, p, dof, _ = chi2_contingency(tab2)
    comp.append({"test": "homolog-class composition among the four plant proteomes", "chi2": c2, "dof": dof, "p": p,
                 "cramers_v": np.sqrt(c2 / (tab2.values.sum() * (min(tab2.shape) - 1)))})
    within = []
    for b in sorted(ps.panel_bin.dropna().unique()):
        pl = ps[ps.tax_group7.eq("Viridiplantae") & ps.panel_bin.eq(b)].plddt_global.dropna().to_numpy()
        for g in ("Animalia", "Fungi"):
            o = ps[ps.tax_group7.eq(g) & ps.panel_bin.eq(b)].plddt_global.dropna().to_numpy()
            if len(pl) >= 20 and len(o) >= 20:
                dlt, pv = cliff(pl, o)
                within.append({"homolog_class": b, "comparison": f"Viridiplantae vs {g}", "n_plants": len(pl), "n_other": len(o),
                               "median_plants": np.median(pl), "median_other": np.median(o), "cliffs_delta": dlt, "p": pv})
    within = pd.DataFrame(within)
    within["p_holm"] = holm(within.p)
    sg = pd.read_csv("/path/to/server_data/conservation/figures/sample_genera_ages.csv")
    sg["tax_group7"] = norm_group(sg.tax_group7)
    sg = sg[sg.age_bin.isin(["all_life", "eukaryotes", "kingdom_only", "family_or_genus"])]
    tab3 = pd.crosstab(sg.tax_group7.eq("Viridiplantae").map({True: "plants", False: "other groups"}), sg.age_bin)
    c2, p, dof, _ = chi2_contingency(tab3)
    comp.append({"test": "GenEra balanced sample: age-bin composition, plants vs all other groups", "chi2": c2, "dof": dof,
                 "p": p, "cramers_v": np.sqrt(c2 / (tab3.values.sum() * (min(tab3.shape) - 1)))})

    pd.concat(group_tables, ignore_index=True).to_csv(OUT / "group_tests.tsv", sep="\t", index=False)
    pd.concat(among_tables, ignore_index=True).to_csv(OUT / "among_plant_dunn.tsv", sep="\t", index=False)
    pd.concat(corr_tables, ignore_index=True).to_csv(OUT / "correlation_tests.tsv", sep="\t", index=False)
    pd.DataFrame(comp).to_csv(OUT / "composition_tests.tsv", sep="\t", index=False)
    within.to_csv(OUT / "within_class_plant_vs_other.tsv", sep="\t", index=False)
    print("STATS_DONE", flush=True)


if __name__ == "__main__":
    main()
