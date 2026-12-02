#!/usr/bin/env python3
"""Alignment depth of the selected proteins and of the plant proteins solved in 2021-2026 (Fig. S19 and its table):
AF2-style Neff of the OpenProteinSet alignments.

Values are those of the merged AFDB v6 set (Section S4.1; Dataset S5 merged_neff.parquet); nothing is recomputed.
Proteins without a value are left out.
  neff_sets.png        log10(AF2-style Neff + 1) of sel3800, pdb3825 (full-length) and the two random baselines
  neff_sets.tsv        per-protein values
  neff_sets_tests.tsv  median, share below 10, Mann-Whitney U / Cliff's delta versus pdb3825
Usage: python plot_neff_sets.py <outdir> <merged_neff.parquet> <per_protein_comparison.tsv>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

OUT, NEFF, PC = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
COL = "AF2-style_Neff"
SETS = [("sel3800", "AI sel3800", "#d95f02"),
        ("pdb3825_full", "PDB 2021–26", "#1b9e77"), ("random_matched", "Random candidates,\nsel3800 species mix", "#7570b3"),
        ("random_pool", "Random\ncandidates", "#666666")]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(width=1.2, length=3, labelsize=8)


def cliff(a, b):
    u = mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue


s10 = pd.read_parquet(NEFF, columns=["db_accession", COL]).drop_duplicates("db_accession")
s10["db_accession"] = s10.db_accession.astype(str)
pc = pd.read_csv(PC, sep="\t", low_memory=False)
pc = pc[pc.set.isin([s for s, _, _ in SETS])].copy()
pc[COL] = pc.accession.astype(str).map(s10.set_index("db_accession")[COL])
pc[f"log10_{COL}"] = np.log10(pc[COL].clip(lower=0) + 1)
pc[["set", "accession", "organism", COL, f"log10_{COL}"]].to_csv(OUT / "neff_sets.tsv", sep="\t", index=False)

rows = []
ref = pc.loc[pc.set.eq("pdb3825_full"), COL].dropna().to_numpy()
for s, label, _ in SETS:
    v = pc.loc[pc.set.eq(s), COL].dropna().to_numpy()
    row = {"set": s, "n_total": int(pc.set.eq(s).sum()), "n_with_af2style": len(v),
           "median_af2style": float(np.median(v)),
           "share_af2style_lt_10": float(np.mean(v < 10))}        # on the values themselves: many are exactly 10
    if s != "pdb3825_full":
        d, p = cliff(v, ref)
        row["cliffs_delta_af2style_vs_pdb3825"] = d
        row["p_af2style_vs_pdb3825"] = p
    rows.append(row)
tests = pd.DataFrame(rows)
tests.to_csv(OUT / "neff_sets_tests.tsv", sep="\t", index=False)
print(tests.T.to_string(), flush=True)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
data = [pc.loc[pc.set.eq(s), f"log10_{COL}"].dropna().to_numpy() for s, _, _ in SETS]
bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6, medianprops={"color": "black"})
for patch, (_, _, color) in zip(bp["boxes"], SETS):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.set_xticks(range(1, len(SETS) + 1), [f"{label}\nn={len(v):,}" for (_, label, _), v in zip(SETS, data)], fontsize=8)
ax.set_ylabel("log10(Neff + 1)")      # Neff as defined in the AlphaFold2 paper (column AF2-style_Neff)
ax.set_title("Alignment depth of AI-selected and recently solved plant proteins")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "neff_sets.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print("DONE", OUT, flush=True)
