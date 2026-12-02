"""Case study: disorder and ordered-only pLDDT in selected plant families.

Families come from hmmscan Pfam hits (pfam_domains_for_all_plants.csv, i-Evalue < 1e-5):
  UGT         UDPGT (PF00201)
  BAHD        Transferase (PF02458)
  Peroxidase  peroxidase (PF00141), class III plant peroxidases
  TE-derived  reverse transcriptase, integrase, gag, transposase domains
Compared against all other proteins of the same plant proteomes.

Input:  /path/to/server_data/disorder/results/merged_per_protein.parquet (from disorder_analysis.py)
Output: /path/to/server_data/disorder/results/D5_families.{png,pdf}, family_summary.csv
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PFAM = Path("/path/to/server_data/disorder/inputs/pfam_domains_for_all_plants.csv")
MERGED = Path("/path/to/server_data/disorder/results/merged_per_protein.parquet")
OUT = Path("/path/to/server_data/disorder/results")
EVALUE = 1e-5
FAMILIES = {
    "UGT": re.compile(r"^UDPGT$"),
    "BAHD": re.compile(r"^Transferase$"),
    "Peroxidase": re.compile(r"^peroxidase$"),
    "TE-derived": re.compile(r"^(RVT_\d|RVT_thumb|rve|Retrotrans_gag|gag_pre-integrs|Transposase_\w+|MULE"
                             r"|DDE_Tnp_\w+|Plant_tran|Dimer_Tnp_hAT|zf-BED|Transpos_assoc|DUF4216|DUF4218)$"),
}
ORDER = list(FAMILIES) + ["Other plant"]


def main():
    global MERGED, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path, default=MERGED)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    MERGED, OUT = args.merged, args.out
    pf = pd.read_csv(PFAM, usecols=["target_name", "query_name", "i_Evalue"])
    pf = pf[pf.i_Evalue < EVALUE]
    fam_of = {}
    for fam, rx in FAMILIES.items():
        for acc in pf.loc[pf.target_name.str.match(rx), "query_name"].unique():
            fam_of.setdefault(acc, fam)

    df = pd.read_parquet(MERGED)
    plants = df[df.superkingdom == "Viridiplantae"].copy()
    plants["family"] = plants.db_accession.map(fam_of).fillna("Other plant")
    covered = plants.db_accession.isin(set(pf.query_name)).mean()
    print(f"plant proteins: {len(plants):,}; with any Pfam hit in the file: {covered:.1%}")

    summary = plants.groupby("family").agg(
        proteins=("afdb_entry_id", "size"),
        median_frac_disordered=("frac_disordered", "median"),
        frac_with_idr30=("n_idr_30", lambda s: float((s > 0).mean())),
        median_plddt_all=("plddt_all", "median"),
        median_plddt_ordered=("plddt_ordered", "median"),
        median_msa_depth=("msa_raw_depth", "median"),
        frac_with_template=("has_template", "mean"),
    ).reindex(ORDER)
    by_species = plants.groupby(["family", "organism_scientific"]).size().unstack(fill_value=0).reindex(ORDER)
    summary.to_csv(OUT / "family_summary.csv")
    by_species.to_csv(OUT / "family_counts_by_species.csv")
    print(summary.round(3).to_string())
    print(by_species.to_string())

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    groups = [plants[plants.family == f] for f in ORDER]
    for ax, col, lab in [(axes[0], "frac_disordered", "Fraction disordered (AIUPred)"),
                         (axes[1], "plddt_all", "Mean pLDDT, all residues"),
                         (axes[2], "plddt_ordered", "Mean pLDDT, ordered residues")]:
        ax.boxplot([g[col].dropna().values for g in groups], showfliers=False,
                   medianprops={"color": "black"})
        ax.set_xticks(range(1, len(ORDER) + 1), [f"{f}\n(n={len(g)})" for f, g in zip(ORDER, groups)],
                      fontsize=8)
        ax.set_ylabel(lab)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"D5_families.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT / 'D5_families.png'}")


if __name__ == "__main__":
    main()
