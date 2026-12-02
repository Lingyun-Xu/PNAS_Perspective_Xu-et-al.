#!/usr/bin/env python3
"""Balanced subsamples and proteome-level test of Table S2, and the plant structures released per year.

  subsamples   1,000 random subsamples (seed 0) of 1,000 models per group of the merged AFDB v6 set (Dataset S5): share of
               subsamples in which plants differ from each other group (two-sided Mann-Whitney U, Holm, p < 0.05)
  proteomes    each of the 47 proteomes as one observation (median global pLDDT; Datasets S5 and S7): Kruskal-Wallis across
               the seven groups and Dunn's tests of plants versus each group (Holm)
  releases     pdb3825 sequences by year of first release in the PDB (Dataset S10)
Usage: python table_s2_subsamples.py <datasets folder> <out.tsv>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import kruskal, mannwhitneyu, norm, rankdata

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
PLANTS = "Viridiplantae"


def holm(p):
    out, run = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


m = pq.read_table(D / "Dataset_S5_alignment_depth/merged_neff.parquet",
                  columns=["db_accession", "tax_group7", "plddt_global"]).to_pandas().dropna()
groups = {k: v.to_numpy() for k, v in m.groupby("tax_group7").plddt_global}
others = [k for k in groups if k != PLANTS]
rng, hits, rows = np.random.default_rng(0), dict.fromkeys(others, 0), []
for _ in range(1000):
    s = {k: rng.choice(v, 1000, replace=False) for k, v in groups.items()}
    adj = holm({k: mannwhitneyu(s[PLANTS], s[k], alternative="two-sided").pvalue for k in others})
    for k in others:
        hits[k] += adj[k] < 0.05
rows += [{"part": "subsamples", "group": k, "value": hits[k] / 10, "what": "% of 1,000 subsamples with p_Holm < 0.05"} for k in others]

d = pq.read_table(D / "Dataset_S7_disorder/merged_per_protein.parquet", columns=["db_accession", "proteome"]).to_pandas()
j = d.dropna().drop_duplicates("db_accession").merge(m.drop_duplicates("db_accession"), on="db_accession")
g = j.groupby("proteome").agg(med=("plddt_global", "median"), grp=("tax_group7", lambda x: x.value_counts().index[0]))
h, p = kruskal(*[v.med.to_numpy() for _, v in g.groupby("grp")])
rows.append({"part": "proteomes", "group": "all seven", "value": h, "p": p, "what": f"Kruskal-Wallis H, {len(g)} proteomes"})
r, n = rankdata(g.med), len(g)
_, ties = np.unique(g.med, return_counts=True)
var = n * (n + 1) / 12 - (ties ** 3 - ties).sum() / (12 * (n - 1))
mean_rank, size = {k: r[g.grp.eq(k)].mean() for k in g.grp.unique()}, g.grp.value_counts()
z = {k: (mean_rank[PLANTS] - mean_rank[k]) / np.sqrt(var * (1 / size[PLANTS] + 1 / size[k])) for k in size.index if k != PLANTS}
raw = {k: 2 * norm.sf(abs(v)) for k, v in z.items()}
six = holm(raw)
allz = {(a, b): 2 * norm.sf(abs(mean_rank[a] - mean_rank[b]) / np.sqrt(var * (1 / size[a] + 1 / size[b])))
        for i, a in enumerate(size.index) for b in size.index[i + 1:]}
full = holm(allz)
for k in z:
    pair = (PLANTS, k) if (PLANTS, k) in full else (k, PLANTS)
    rows.append({"part": "proteomes", "group": k, "value": z[k], "p": six[k], "p_holm_21_pairs": full[pair],
                 "what": "Dunn z, plants versus the group (p, Holm over the six comparisons with plants)"})

c = pd.read_csv(D / "Dataset_S10_compared_protein_sets/per_protein_comparison.tsv", sep="\t", low_memory=False)
y = pd.to_datetime(c[c.set.eq("pdb3825_construct")].first_release, utc=True).dt.year
rows += [{"part": "releases", "group": str(k), "value": int(v), "what": "pdb3825 sequences first released in this year"}
         for k, v in y.value_counts().sort_index().items() if k >= 2021]
t = pd.DataFrame(rows)
t.to_csv(OUT, sep="\t", index=False)
print(t.to_string(index=False))
