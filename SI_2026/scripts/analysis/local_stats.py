#!/usr/bin/env python3
"""Statistics computed from local result tables (run with workstation Python: scipy, pandas, pyarrow).

  counterfactual_tests.tsv  real vs AI-selected additions (main-text Fig. 3): McNemar test on 'brought >= 0.1 closer'
                       for the same 175,796 candidates, Wilcoxon signed-rank on paired gains (AI - real) with
                       matched-pairs rank-biserial r, overall and per species group (campaign/set2/results/evaluation.parquet)
  genera_tests.tsv     GenEra: age-bin composition sel3800 vs pdb3825 (chi-square, Cramer's V); pLDDT across age bins
                       (Kruskal-Wallis, Spearman trend with age rank) and composition among species, for sel3800
  v4_tests.tsv         original AFDB v4 data (Fig. 1a): plants vs each group (Cliff's delta, Holm), Kruskal-Wallis;
  v4_among_plants.tsv  among the four plant proteomes (Kruskal-Wallis, Dunn-Holm, Cliff's delta)
  search_tests.tsv     search-based density change: Wilcoxon signed-rank (before vs after), McNemar between additions
                       (figures/search_density_change_set2, set2_search_density.py)
  sets_among_species.tsv  the four crop species within sel3800 and pdb3825 (Dataset S10)
sel3800 is the selection made against the baseline template pool (14 Nov 2026). Usage: python local_stats.py [part ...]
(parts: counterfactual genera v4 search among; default all).
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2_contingency, kruskal, mannwhitneyu, norm, rankdata, spearmanr, wilcoxon

B = Path("/path/to/project")
CAMP = B / "template_esm" / "campaign"
OUT = B / "SI_2026" / "statistics"
PLANTS = {"Arabidopsis thaliana": "Arabidopsis", "Glycine max": "soybean", "Oryza sativa subsp. japonica": "rice",
          "Zea mays": "maize"}
AGE = ["all_life", "eukaryotes", "kingdom_only", "family_or_genus"]


def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def cliff(a, b):
    u = mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue


def mcnemar(x, y):
    """x, y boolean arrays for the same items: b = x only, c = y only; exact binomial test."""
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    p = binomtest(c, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, (c / b if b else np.inf), p


def signed_rank(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    w = wilcoxon(d)
    r = rankdata(np.abs(d))
    rb = (r[d > 0].sum() - r[d < 0].sum()) / r.sum()
    return w.pvalue, rb, len(d)


def dunn(groups):
    names = list(groups)
    allv = np.concatenate([groups[k] for k in names])
    ranks, n = rankdata(allv), len(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12 * (n - 1))
    pos, mr, sz = 0, {}, {}
    for k in names:
        mr[k], sz[k] = ranks[pos:pos + len(groups[k])].mean(), len(groups[k])
        pos += len(groups[k])
    rows = []
    for a, b in combinations(names, 2):
        z = (mr[a] - mr[b]) / np.sqrt((n * (n + 1) / 12 - tie) * (1 / sz[a] + 1 / sz[b]))
        rows.append({"a": a, "b": b, "median_a": np.median(groups[a]), "median_b": np.median(groups[b]), "dunn_z": z,
                     "p": 2 * norm.sf(abs(z)), "cliffs_delta": cliff(groups[a], groups[b])[0]})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


def counterfactual():
    ev = pd.read_parquet(CAMP / "set2" / "results" / "evaluation.parquet")
    ev = ev.rename(columns={"base": "base_3800", "real": "real_3800", "ai": "ai_3800"})
    assert len(ev) == 175796, len(ev)
    rows = []
    for comp in ("3800",):
        base, real, ai = ev[f"base_{comp}"], ev[f"real_{comp}"], ev[f"ai_{comp}"]
        for name, mask in [("all", np.ones(len(ev), bool))] + [(g, ev.genus_group.eq(g).to_numpy()) for g in
                                                                ["Oryza", "Zea", "Glycine", "Arabidopsis", "other"]]:
            gr, ga = (base - real)[mask].to_numpy(), (base - ai)[mask].to_numpy()
            b, c, ratio, p = mcnemar(gr >= 0.1, ga >= 0.1)
            pw, rb, nz = signed_rank(ga - gr)
            rows.append({"comparison": comp, "subset": name, "n": int(mask.sum()),
                         "pct_closer_0.1_real": 100 * (gr >= 0.1).mean(), "pct_closer_0.1_ai": 100 * (ga >= 0.1).mean(),
                         "mcnemar_real_only": b, "mcnemar_ai_only": c, "odds_ratio_ai_vs_real": ratio, "mcnemar_p": p,
                         "median_paired_gain_difference": float(np.median(ga - gr)),
                         "wilcoxon_p": pw, "rank_biserial_ai_minus_real": rb, "n_nonzero_pairs": nz})
    t = pd.DataFrame(rows)
    t["mcnemar_p_holm"] = holm(t.mcnemar_p)
    t["wilcoxon_p_holm"] = holm(t.wilcoxon_p)
    t.to_csv(OUT / "counterfactual_tests.tsv", sep="\t", index=False)
    # does the AI advantage differ among the four crop species? chi-square on the discordant pairs; Kruskal-Wallis
    # and Dunn-Holm on the paired gain difference (AI - real)
    crops = {"Oryza": "rice", "Zea": "maize", "Glycine": "soybean", "Arabidopsis": "Arabidopsis"}
    het, pair = [], []
    for comp in ("3800",):
        sub = t[t.comparison.eq(comp) & t.subset.isin(list(crops))]
        tab = sub[["mcnemar_real_only", "mcnemar_ai_only"]].to_numpy()
        c2, p, dof, _ = chi2_contingency(tab)
        het.append({"comparison": comp, "test": "discordant pairs (real only / AI only) among species, chi-square",
                    "statistic": c2, "dof": dof, "p": p, "effect": np.sqrt(c2 / tab.sum()), "effect_name": "Cramer's V"})
        diffs = {crops[g]: ((ev[f"base_{comp}"] - ev[f"ai_{comp}"]) - (ev[f"base_{comp}"] - ev[f"real_{comp}"]))[ev.genus_group.eq(g)].to_numpy()
                 for g in crops}
        h, p = kruskal(*diffs.values())
        n = sum(len(v) for v in diffs.values())
        het.append({"comparison": comp, "test": "paired gain difference (AI - real) among species, Kruskal-Wallis",
                    "statistic": h, "dof": len(diffs) - 1, "p": p, "effect": h / (n - 1), "effect_name": "epsilon^2",
                    **{f"median_{k}": float(np.median(v)) for k, v in diffs.items()}})
        d = dunn(diffs)
        d.insert(0, "comparison", comp)
        pair.append(d)
    pd.DataFrame(het).to_csv(OUT / "counterfactual_species_tests.tsv", sep="\t", index=False)
    pd.concat(pair).to_csv(OUT / "counterfactual_species_dunn.tsv", sep="\t", index=False)
    return t


def genera():
    sets = {}
    g = pd.read_csv(B / "SI_2026" / "datasets" / "Dataset_S12_source_data_SI_figures" / "FigS20" / "sel3800_genera_ages.csv")
    g["plant"] = g.organism.map(PLANTS)
    sets["sel3800"] = g[g.age_bin.isin(AGE)]
    pdb = CAMP / "pdb3825" / "results" / "pdb3825_genera_ages.tsv"
    if pdb.exists():
        p = pd.read_csv(pdb, sep="\t")
        sets["pdb3825"] = p[p.age_bin.isin(AGE)]
    rows = []
    for a, b in combinations(sets, 2):
        tab = pd.DataFrame({k: sets[k].age_bin.value_counts().reindex(AGE, fill_value=0) for k in (a, b)}).T
        c2, pv, dof, _ = chi2_contingency(tab)
        rows.append({"test": f"age-bin composition {a} vs {b}", "statistic": c2, "dof": dof, "p": pv,
                     "effect": np.sqrt(c2 / tab.values.sum()), "effect_name": "Cramer's V",
                     "counts": "; ".join(f"{k}: " + ", ".join(f"{bn}={int(v)}" for bn, v in tab.loc[k].items()) for k in tab.index)})
    for k in ("sel3800",):
        g = sets[k].dropna(subset=["plddt_global"])
        h = kruskal(*[g.loc[g.age_bin.eq(b), "plddt_global"] for b in AGE if g.age_bin.eq(b).sum() >= 5])
        rho, pr = spearmanr(g.age_bin.map({b: i for i, b in enumerate(AGE)}), g.plddt_global)
        rows.append({"test": f"{k}: pLDDT across age bins (Kruskal-Wallis)", "statistic": h.statistic, "p": h.pvalue,
                     "effect": h.statistic / (len(g) - 1), "effect_name": "epsilon^2"})
        rows.append({"test": f"{k}: trend of pLDDT with younger age (Spearman, age rank 0-3)", "statistic": rho, "p": pr,
                     "effect": rho, "effect_name": "Spearman rho"})
        sp = sets[k].dropna(subset=["plant"])
        tab = pd.crosstab(sp.plant, sp.age_bin).reindex(columns=AGE, fill_value=0)
        tab = tab[tab.sum(axis=1) >= 20]
        c2, pv, dof, _ = chi2_contingency(tab)
        rows.append({"test": f"{k}: age-bin composition among plant species", "statistic": c2, "dof": dof, "p": pv,
                     "effect": np.sqrt(c2 / (tab.values.sum() * (min(tab.shape) - 1))), "effect_name": "Cramer's V",
                     "counts": "; ".join(f"{s}: " + ", ".join(f"{bn}={int(v)}" for bn, v in tab.loc[s].items()) for s in tab.index)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "genera_tests.tsv", sep="\t", index=False)
    return t


def v4():
    v = pd.read_parquet(B / "AF2_model_proteome" / "AF2_48_model_oganisms.parquet",
                        columns=["plddt", "organism_scientific", "db_accession"])
    v["plddt"] = pd.to_numeric(v.plddt, errors="coerce")
    v6 = pd.read_parquet(CAMP / "v4v6" / "v6_plddt_for_v4v6.parquet", columns=["organism_scientific", "tax_group7"])
    v6 = v6.dropna()
    org_group = v6.groupby("organism_scientific").tax_group7.agg(lambda s: s.mode().iat[0]).to_dict()
    v["group"] = v.organism_scientific.map(org_group).replace({"Parasitic Worms": "Animalia", "Parasitic worms": "Animalia"})
    missing = sorted(v.loc[v.group.isna(), "organism_scientific"].unique())
    v.loc[v.organism_scientific.str.startswith("Mycobacterium", na=False) & v.group.isna(), "group"] = "Bacteria"
    v.loc[v.organism_scientific.str.startswith("Enterococcus", na=False) & v.group.isna(), "group"] = "Bacteria"
    v.loc[v.organism_scientific.str.startswith("Nocardia", na=False) & v.group.isna(), "group"] = "Bacteria"
    print("v4 group sizes", v.group.value_counts(dropna=False).to_dict())
    six = ["Archaea", "Bacteria", "Fungi", "Animalia", "Viridiplantae", "Protist"]
    groups = {g: v.loc[v.group.eq(g), "plddt"].dropna().to_numpy() for g in six}
    h = kruskal(*groups.values())
    n = sum(len(x) for x in groups.values())
    rows = [{"comparison": "Kruskal-Wallis across six groups (AFDB v4)", "n": n, "statistic": h.statistic,
             "effect": h.statistic / (n - 1), "effect_name": "epsilon^2", "p": h.pvalue,
             "note": f"unmapped organisms assigned manually: {missing}"}]
    vs = []
    for g in six:
        if g != "Viridiplantae":
            d, p = cliff(groups["Viridiplantae"], groups[g])
            vs.append({"comparison": f"Viridiplantae vs {g} (AFDB v4)", "n": len(groups["Viridiplantae"]) + len(groups[g]),
                       "median_plants": np.median(groups["Viridiplantae"]), "median_other": np.median(groups[g]),
                       "effect": d, "effect_name": "Cliff's delta (plants vs other)", "p": p})
    vs = pd.DataFrame(vs)
    vs["p_holm"] = holm(vs.p)
    pg = {PLANTS[o]: v.loc[v.organism_scientific.eq(o), "plddt"].dropna().to_numpy() for o in PLANTS}
    h2 = kruskal(*pg.values())
    n2 = sum(len(x) for x in pg.values())
    rows.append({"comparison": "Kruskal-Wallis among the four plant proteomes (AFDB v4)", "n": n2, "statistic": h2.statistic,
                 "effect": h2.statistic / (n2 - 1), "effect_name": "epsilon^2", "p": h2.pvalue,
                 **{f"median_{k}": np.median(x) for k, x in pg.items()}})
    pd.concat([pd.DataFrame(rows), vs], ignore_index=True).to_csv(OUT / "v4_tests.tsv", sep="\t", index=False)
    dunn(pg).to_csv(OUT / "v4_among_plants.tsv", sep="\t", index=False)


def search():
    d = CAMP / "figures" / "search_density_change_set2"
    rows, pairs = [], {}
    for search_name in ("hhsearch", "foldseek"):
        for comp in ("sel3800", "pdb3825"):
            f = d / f"{search_name}_{comp}_pairs.tsv"
            if not f.exists():
                continue
            t = pd.read_csv(f, sep="\t")
            pairs[(search_name, comp)] = t.set_index("db_accession")
            gain = t.d_before - t.d_after
            pw, rb, nz = signed_rank(gain)
            sw = t[t.top_is_added.astype(bool)]
            g_sw = (sw.d_before - sw.d_after)
            rows.append({"search": search_name, "comparison": comp, "n": len(t), "switched_to_added": len(sw),
                         "pct_switched": 100 * len(sw) / len(t), "median_gain_switched": g_sw.median(),
                         "pct_switched_closer": 100 * (g_sw > 0).mean() if len(sw) else np.nan,
                         "sign_test_switched_p": binomtest(int((g_sw > 0).sum()), int((g_sw != 0).sum()), 0.5).pvalue if len(sw) else np.nan,
                         "wilcoxon_all_p": pw, "rank_biserial_all": rb, "mean_before": t.d_before.mean(), "mean_after": t.d_after.mean()})
    for search_name in ("hhsearch", "foldseek"):
        for ai in ("sel3800",):
            if (search_name, ai) in pairs and (search_name, "pdb3825") in pairs:
                a, r = pairs[(search_name, ai)], pairs[(search_name, "pdb3825")]
                common = a.index.intersection(r.index)
                a, r = a.loc[common], r.loc[common]
                b, c, ratio, p = mcnemar(r.top_is_added.astype(bool).to_numpy(), a.top_is_added.astype(bool).to_numpy())
                ga = (a.d_before - a.d_after)[a.top_is_added.astype(bool)]
                gr = (r.d_before - r.d_after)[r.top_is_added.astype(bool)]
                dlt, pm = cliff(ga, gr) if len(ga) and len(gr) else (np.nan, np.nan)
                rows.append({"search": search_name, "comparison": f"{ai} vs pdb3825 (same proteins)", "n": len(common),
                             "mcnemar_pdb3825_only": b, "mcnemar_ai_only": c, "odds_ratio_ai_vs_real": ratio, "mcnemar_p": p,
                             "cliffs_delta_gain_switched_ai_vs_real": dlt, "mannwhitney_p": pm})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "search_tests.tsv", sep="\t", index=False)
    return t


def among_species():
    """Within each protein set (sel3800, pdb3825 full-length), compare the four crop species:
    Kruskal-Wallis (epsilon^2) for continuous measures, chi-square (Cramer's V) for proportions."""
    pc = pd.read_csv(B / "SI_2026" / "datasets" / "Dataset_S10_compared_protein_sets" / "per_protein_comparison.tsv",
                     sep="\t", low_memory=False)
    cont = {"plddt": "AFDB v6 global pLDDT", "frac_disordered": "Disordered fraction", "length": "Length",
            "n_plant_homologs": "Plant homologs (MMseqs2, both >= 50%)", "d_homolog_mean": "Average homolog distance"}
    prop = {"uncharacterized": "Uncharacterized", "has_pfam": ">= 1 Pfam domain", "age_all_life": "Gene age: all life",
            "age_family_genus": "Gene age: family/genus only"}
    rows = []
    for s in ("sel3800", "pdb3825_full"):
        sub = pc[pc.set.eq(s) & pc.crop.notna()]
        for col, lab in cont.items():
            g = {c: v[col].dropna().to_numpy(float) for c, v in sub.groupby("crop") if v[col].notna().sum() >= 10}
            if len(g) < 2:
                continue
            h, p = kruskal(*g.values())
            n = sum(len(v) for v in g.values())
            rows.append({"set": s, "measure": lab, "test": "Kruskal-Wallis", "n": n, "statistic": h, "p": p,
                         "effect": h / (n - 1), "effect_name": "epsilon^2",
                         **{f"{c}": float(np.median(v)) for c, v in g.items()}})
        for col, lab in prop.items():
            v = sub[[col, "crop"]].dropna()
            if v.empty:
                continue
            tab = pd.crosstab(v.crop, v[col].astype(str).str.lower().isin(["true", "1", "1.0"]))
            if tab.shape[1] < 2 or tab.shape[0] < 2:
                continue
            c2, p, dof, _ = chi2_contingency(tab.to_numpy())
            rows.append({"set": s, "measure": lab, "test": "chi-square", "n": int(tab.to_numpy().sum()), "statistic": c2,
                         "p": p, "effect": np.sqrt(c2 / (tab.to_numpy().sum() * (min(tab.shape) - 1))),
                         "effect_name": "Cramer's V",
                         **{c: 100 * tab.loc[c, True] / tab.loc[c].sum() if True in tab.columns else np.nan for c in tab.index}})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "sets_among_species.tsv", sep="\t", index=False)
    return t


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    parts = sys.argv[1:] or ["counterfactual", "genera", "v4", "search", "among"]
    if "counterfactual" in parts:
        print(counterfactual().round(4).to_string(index=False))
        print(pd.read_csv(OUT / "counterfactual_species_tests.tsv", sep="\t").round(4).to_string(index=False))
        print(pd.read_csv(OUT / "counterfactual_species_dunn.tsv", sep="\t").round(4).to_string(index=False))
    if "genera" in parts:
        print(genera().drop(columns=["counts"], errors="ignore").to_string(index=False))
    if "v4" in parts:
        v4()
        print(pd.read_csv(OUT / "v4_tests.tsv", sep="\t").drop(columns=["note"], errors="ignore").round(4).to_string(index=False))
        print(pd.read_csv(OUT / "v4_among_plants.tsv", sep="\t").round(4).to_string(index=False))
    if "search" in parts:
        s = search()
        print(s.round(4).to_string(index=False) if len(s) else "search pairs not yet available")
    if "among" in parts:
        print(among_species().round(4).to_string(index=False))
