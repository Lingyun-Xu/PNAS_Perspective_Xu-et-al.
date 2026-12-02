#!/usr/bin/env python3
"""Statistics that accompany the updated main-text figures (Figs. 1-3, S13): every comparison is plants versus each
other group or species. Writes statistics/*.tsv.
  Fig. 1a  global pLDDT by group (991,829 merged AFDB v6 proteins): n, median, IQR, mean; Kruskal-Wallis H with
           epsilon^2 = H / (n - 1); plants vs each group: two-sided Mann-Whitney U (Holm over six), Cliff's delta
  Fig. 1b  pLDDT vs AFDB MSA depth: OLS (slope per 1,000 sequences, 95% CI, R^2), Pearson r, Spearman rho, overall and
           by group; MSA depth by group with plants vs each group as in 1a
  Fig. 1c  pLDDT vs closest-template distance (946,037 models with templates): as 1b
  Fig. 1d-k  four plant proteomes vs E. coli, S. cerevisiae, H. sapiens: template distance (d-g) and MSA depth (h-k):
           n, median, IQR; Mann-Whitney U (Holm over three), Cliff's delta, Kolmogorov-Smirnov D, JSD (base 2, KDE)
  Fig. 1b, 1c species versions: OLS fits over the four species and per species; Neff versions of 1b (Neff per
           residue; Neff) and 1h-k (Neff): fits, values by species and plants vs each species as in 1d-k
  Fig. 1b, 1h-k AF2-style Neff and AF2-style Neff/length versions: fits, values by species and plants vs each species
           as in 1d-k
  Fig. 1c nearest-PDB version: pLDDT vs the distance to the nearest sequence of the September 2026 PDB, every protein of
           the four species: fits, values by species and plants vs each species as in 1d-k; correlations of the
           closest-template and nearest-PDB distances with pLDDT on the different protein subsets
Cliff's delta = P(plant > other) - P(plant < other) = 2U/(n1 n2) - 1 (negative: plant values lower).
Usage: python maintext_statistics.py <SI_2026/datasets> <updated_maintext_figure dir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

D, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
S = ROOT / "statistics"
S.mkdir(parents=True, exist_ok=True)
GROUPS = ["Viridiplantae", "Animalia", "Fungi", "Bacteria", "Archaea", "Protist", "Parasitic Worms"]
SPECIES_PROTEOMES = {"PLANT": ("_ARATH", "_ORYSJ", "_MAIZE", "_SOYBN"), "ECOLI": ("_ECOLI",), "YEAST": ("_YEAST",),
                     "HUMAN": ("_HUMAN",)}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def magnitude(d):
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def describe(by, value):
    rows = []
    for g, v in by.items():
        v = np.asarray(v, float)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        p5, p95 = np.percentile(v, [5, 95])
        rows.append({"group": g, "n": len(v), "median": med, "Q1": q1, "Q3": q3, "mean": v.mean(), "P5": p5,
                     "P95": p95})
    return pd.DataFrame(rows)


def plant_vs(by, ref, others, ks=False):
    rows = []
    x = np.asarray(by[ref], float)
    for g in others:
        y = np.asarray(by[g], float)
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        r = {"comparison": f"{ref} vs {g}", "n plants": len(x), "n other": len(y),
             "median plants": float(np.median(x)), "median other": float(np.median(y)),
             "Cliff's delta": 2 * u / (len(x) * len(y)) - 1, "p (Mann-Whitney)": p}
        if ks:
            k = stats.ks_2samp(x, y)
            r.update({"KS D": k.statistic, "p (KS)": k.pvalue})
        rows.append(r)
    t = pd.DataFrame(rows)
    t["p Holm"] = holm(t["p (Mann-Whitney)"])
    t["magnitude"] = t["Cliff's delta"].map(magnitude)
    return t


def kruskal(by):
    vals = [np.asarray(v, float) for v in by.values()]
    h, p = stats.kruskal(*vals)
    n = sum(len(v) for v in vals)
    return {"H": h, "p": p, "epsilon^2": h / (n - 1), "n": n}


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    res = stats.linregress(x, y)
    tcrit = stats.t.ppf(0.975, len(x) - 2)
    return {"n": len(x), "slope": res.slope, "slope CI low": res.slope - tcrit * res.stderr,
            "slope CI high": res.slope + tcrit * res.stderr, "intercept": res.intercept, "R2": res.rvalue ** 2,
            "Pearson r": res.rvalue, "p (slope)": res.pvalue, "Spearman rho": stats.spearmanr(x, y).correlation}


m = pd.read_parquet(D / "Dataset_S5_alignment_depth/merged_neff.parquet",
                    columns=["db_accession", "tax_group7", "plddt_global", "msa_raw_depth", "neff", "neff_per_len",
                             "AF2-style_Neff", "query_length"])
t = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS06_S07/template_distances.parquet",
                    columns=["db_accession", "tax_group7", "plddt_global", "n_templates", "d_template_min"])
t = t[(t.n_templates.fillna(0) > 0) & np.isfinite(t.d_template_min)]
p = pd.read_parquet(D / "Dataset_S7_disorder/merged_per_protein.parquet", columns=["db_accession", "proteome"])
p = p.dropna(subset=["proteome"]).drop_duplicates("db_accession")
lab = pd.Series(np.nan, index=p.index, dtype=object)
for sp, suffixes in SPECIES_PROTEOMES.items():
    lab[p.proteome.str.endswith(suffixes)] = sp
species = p.assign(species=lab).dropna(subset=["species"]).set_index("db_accession").species
others = [g for g in GROUPS if g != "Viridiplantae"]

# ---------------------------------------------------------------- 1a
by = {g: m.loc[m.tax_group7 == g, "plddt_global"] for g in GROUPS}
describe(by, "plddt").to_csv(S / "fig1a_plddt_by_group.tsv", sep="\t", index=False)
plant_vs(by, "Viridiplantae", others).to_csv(S / "fig1a_plants_vs_groups.tsv", sep="\t", index=False)
kw = {"1a pLDDT": kruskal(by)}

# ---------------------------------------------------------------- 1b, 1c
fits = [{"panel": "1b all", **ols(m.msa_raw_depth / 1000, m.plddt_global)},
        {"panel": "1c all", **ols(t.d_template_min, t.plddt_global)}]
for g in GROUPS:
    s = m[m.tax_group7 == g]
    fits.append({"panel": f"1b {g}", **ols(s.msa_raw_depth / 1000, s.plddt_global)})
    s = t[t.tax_group7 == g]
    fits.append({"panel": f"1c {g}", **ols(s.d_template_min, s.plddt_global)})
pd.DataFrame(fits).to_csv(S / "fig1bc_fits.tsv", sep="\t", index=False)
by_d = {g: m.loc[m.tax_group7 == g, "msa_raw_depth"] for g in GROUPS}
describe(by_d, "depth").to_csv(S / "fig1b_msa_depth_by_group.tsv", sep="\t", index=False)
plant_vs(by_d, "Viridiplantae", others).to_csv(S / "fig1b_plants_vs_groups_msa_depth.tsv", sep="\t", index=False)
kw["1b MSA depth"] = kruskal(by_d)
by_t = {g: t.loc[t.tax_group7 == g, "d_template_min"] for g in GROUPS}
describe(by_t, "dt").to_csv(S / "fig1c_template_distance_by_group.tsv", sep="\t", index=False)
plant_vs(by_t, "Viridiplantae", others).to_csv(S / "fig1c_plants_vs_groups_template_distance.tsv", sep="\t",
                                                index=False)
kw["1c template distance"] = kruskal(by_t)
by_tp = {g: t.loc[t.tax_group7 == g, "plddt_global"] for g in GROUPS}
plant_vs(by_tp, "Viridiplantae", others).to_csv(S / "fig1c_plants_vs_groups_plddt_with_templates.tsv", sep="\t",
                                                 index=False)
pd.DataFrame(kw).T.to_csv(S / "fig1_kruskal.tsv", sep="\t")

# ---------------------------------------------------------------- 1d-k
t["species"] = t.db_accession.map(species)
m["species"] = m.db_accession.map(species)
sp_t = {s: t.loc[t.species == s, "d_template_min"] for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]}
sp_m = {s: m.loc[m.species == s, "msa_raw_depth"] for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]}
sp_pl = {s: m.loc[m.species == s, "plddt_global"] for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]}
for name, data in (("fig1dg_template_distance", sp_t), ("fig1hk_msa_depth", sp_m), ("fig1dk_plddt", sp_pl)):
    describe(data, name).to_csv(S / f"{name}_by_species.tsv", sep="\t", index=False)
    plant_vs(data, "PLANT", ["ECOLI", "YEAST", "HUMAN"], ks=True).to_csv(S / f"{name}_plants_vs_species.tsv",
                                                                        sep="\t", index=False)

# ---------------------------------------------------------------- 1b, 1c species versions (line over the four species)
ms, ts = m.dropna(subset=["species"]), t.dropna(subset=["species"])
sfits = [{"panel": "1b species all", **ols(ms.msa_raw_depth / 1000, ms.plddt_global)},
         {"panel": "1c species all", **ols(ts.d_template_min, ts.plddt_global)}]
for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]:
    a, b = ms[ms.species == s], ts[ts.species == s]
    sfits.append({"panel": f"1b species {s}", **ols(a.msa_raw_depth / 1000, a.plddt_global)})
    sfits.append({"panel": f"1c species {s}", **ols(b.d_template_min, b.plddt_global)})
# Neff of the assigned OpenProteinSet alignment (the proteins of SI Fig. S4B; proteins without one dropped):
# Neff per residue (first Neff version of 1b) and Neff (1b Neff version, slope per 1,000; 1h-k Neff version)
mn = ms.dropna(subset=["neff_per_len"])
sfits.append({"panel": "1b Neff species all", **ols(mn.neff_per_len, mn.plddt_global)})
for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]:
    a = mn[mn.species == s]
    sfits.append({"panel": f"1b Neff species {s}", **ols(a.neff_per_len, a.plddt_global)})
sfits.append({"panel": "1b Neff version all", **ols(mn.neff / 1000, mn.plddt_global)})
for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]:
    a = mn[mn.species == s]
    sfits.append({"panel": f"1b Neff version {s}", **ols(a.neff / 1000, a.plddt_global)})
# AF2-style Neff of the same alignments (depth per position, Jumper et al. 2021): 1b and 1h-k versions, slope per 1,000
ma = ms.dropna(subset=["AF2-style_Neff"])
sfits.append({"panel": "1b AF2-style Neff all", **ols(ma["AF2-style_Neff"] / 1000, ma.plddt_global)})
for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]:
    a = ma[ma.species == s]
    sfits.append({"panel": f"1b AF2-style Neff {s}", **ols(a["AF2-style_Neff"] / 1000, a.plddt_global)})
sp_af2 = {s: ma.loc[ma.species == s, "AF2-style_Neff"] for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]}
describe(sp_af2, "af2").assign(max=[float(v.max()) for v in sp_af2.values()]).to_csv(
    S / "fig1hk_af2style_neff_by_species.tsv", sep="\t", index=False)
plant_vs(sp_af2, "PLANT", ["ECOLI", "YEAST", "HUMAN"], ks=True).to_csv(S / "fig1hk_af2style_neff_plants_vs_species.tsv",
                                                                       sep="\t", index=False)
# AF2-style Neff / length, the length being that of Neff/length (the query of the alignment)
ma = ma.assign(af2_per_len=ma["AF2-style_Neff"] / ma.query_length)
sfits.append({"panel": "1b AF2-style Neff length all", **ols(ma.af2_per_len, ma.plddt_global)})
for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]:
    a = ma[ma.species == s]
    sfits.append({"panel": f"1b AF2-style Neff length {s}", **ols(a.af2_per_len, a.plddt_global)})
sp_afl = {s: ma.loc[ma.species == s, "af2_per_len"] for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]}
describe(sp_afl, "af2len").assign(max=[float(v.max()) for v in sp_afl.values()],
                                  **{"beyond 30": [int((v > 30).sum()) for v in sp_afl.values()]}).to_csv(
    S / "fig1hk_af2style_neff_length_by_species.tsv", sep="\t", index=False)
plant_vs(sp_afl, "PLANT", ["ECOLI", "YEAST", "HUMAN"], ks=True).to_csv(
    S / "fig1hk_af2style_neff_length_plants_vs_species.tsv", sep="\t", index=False)
# 1c nearest-PDB version: every protein of the four species (the distance needs no template; own chains removed)
tn = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS06_S07/template_distances.parquet",
                     columns=["db_accession", "plddt_global", "in_pdb", "n_templates", "d_template_min",
                              "d_nearest_now", "d_nearest_asof"])
tn["species"] = tn.db_accession.map(species)
tn = tn.dropna(subset=["species", "d_nearest_now"])
sfits.append({"panel": "1c nearest PDB all", **ols(tn.d_nearest_now, tn.plddt_global)})
for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]:
    a = tn[tn.species == s]
    sfits.append({"panel": f"1c nearest PDB {s}", **ols(a.d_nearest_now, a.plddt_global)})
pd.DataFrame(sfits).to_csv(S / "fig1bc_species_fits.tsv", sep="\t", index=False)
sp_near = {s: tn.loc[tn.species == s, "d_nearest_now"] for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]}
describe(sp_near, "near").assign(max=[float(v.max()) for v in sp_near.values()]).to_csv(
    S / "fig1c_nearest_pdb_by_species.tsv", sep="\t", index=False)
plant_vs(sp_near, "PLANT", ["ECOLI", "YEAST", "HUMAN"], ks=True).to_csv(S / "fig1c_nearest_pdb_plants_vs_species.tsv",
                                                                        sep="\t", index=False)
own = tn.in_pdb.astype(bool)
with_t = (tn.n_templates.fillna(0) > 0) & np.isfinite(tn.d_template_min)
near_rows = []
for label, sub, col in [("Closest template; proteins with templates (the current 1c)", tn[with_t], "d_template_min"),
                        ("Nearest PDB, September 2026; all proteins (this version)", tn, "d_nearest_now"),
                        ("Nearest PDB, September 2026; the proteins of the current 1c", tn[with_t], "d_nearest_now"),
                        ("Nearest PDB, September 2026; no own PDB structure", tn[~own], "d_nearest_now"),
                        ("Nearest PDB, September 2026; own PDB structure (nearest other chain)", tn[own], "d_nearest_now"),
                        ("Nearest PDB, September 2026; modelled without templates", tn[~with_t], "d_nearest_now"),
                        ("Nearest PDB when the model was built; all proteins", tn, "d_nearest_asof")]:
    sub = sub[np.isfinite(sub[col])]
    near_rows.append({"x axis; proteins": label, "n": len(sub), "Pearson r": stats.pearsonr(sub[col], sub.plddt_global)[0],
                      "Spearman rho": stats.spearmanr(sub[col], sub.plddt_global).correlation})
pd.DataFrame(near_rows).to_csv(S / "fig1c_nearest_pdb_correlations.tsv", sep="\t", index=False)
sp_neff = {s: mn.loc[mn.species == s, "neff"] for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]}
describe(sp_neff, "neff").assign(**{"share above 1,000 (%)": [float((v > 1000).mean() * 100) for v in sp_neff.values()],
                                    "max": [float(v.max()) for v in sp_neff.values()]}).to_csv(
    S / "fig1hk_neff_by_species.tsv", sep="\t", index=False)
plant_vs(sp_neff, "PLANT", ["ECOLI", "YEAST", "HUMAN"], ks=True).to_csv(S / "fig1hk_neff_plants_vs_species.tsv",
                                                                        sep="\t", index=False)
sp_n = {s: mn.loc[mn.species == s, "neff_per_len"] for s in ["PLANT", "ECOLI", "YEAST", "HUMAN"]}
describe(sp_n, "neff").assign(**{"without alignment": [int(ms.species.eq(s).sum() - len(v)) for s, v in sp_n.items()],
                                 "max": [float(v.max()) for v in sp_n.values()]}).to_csv(
    S / "fig1b_neff_per_len_by_species.tsv", sep="\t", index=False)
plant_vs(sp_n, "PLANT", ["ECOLI", "YEAST", "HUMAN"], ks=True).to_csv(S / "fig1b_neff_per_len_plants_vs_species.tsv",
                                                                     sep="\t", index=False)
print("written", sorted(x.name for x in S.glob("*.tsv")))
