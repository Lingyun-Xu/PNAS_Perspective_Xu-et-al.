"""pLDDT density, 7 groups, for the union of the 47 proteomes and Swiss-Prot (AFDB v6).

Proteins in both sets are counted once (by UniProt accession; the proteome copy is kept).
Swiss-Prot entries from the 7 parasitic-worm species of the 47 proteomes go to "Parasitic Worms";
other Swiss-Prot entries keep tax_group6. Fragmented proteins are excluded (see plot_plddt_density.py).

Usage: python plot_merged_7groups.py [--out /path/to/server_data/afdb_v6/figures]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_plddt_density import BASE, load, panel


def build_merged(verbose=True):
    prot = load("AF2_48_proteomes_v6.parquet")
    sp = load("AF2_swissprot_v6.parquet")
    sp = sp[sp.tax_group6 != "Other"].copy()

    species = lambda s: s.fillna("").str.split().str[:2].str.join(" ")
    worm_species = set(species(prot.loc[prot.tax_group7 == "Parasitic Worms", "organism_scientific"]))
    sp["tax_group7"] = np.where(species(sp.organism_scientific).isin(worm_species),
                                "Parasitic Worms", sp.tax_group6)

    shared = set(prot.db_accession) & set(sp.db_accession)
    sp_only = sp[~sp.db_accession.isin(shared)].assign(proteome=None)
    merged = pd.concat([prot.assign(source="proteome"), sp_only.assign(source="swissprot")],
                       ignore_index=True)
    if verbose:
        both = prot[prot.db_accession.isin(shared)].set_index("db_accession").plddt_global
        sp_both = sp[sp.db_accession.isin(shared)].set_index("db_accession").plddt_global
        diff = (both - sp_both.reindex(both.index)).abs()
        print(f"proteomes {len(prot):,} | Swiss-Prot {len(sp):,} | shared accessions {len(shared):,} "
              f"(max |pLDDT diff| {diff.max():.3f})")
        print("Swiss-Prot entries moved to Parasitic Worms:", int((sp.tax_group7 == "Parasitic Worms").sum()),
              sorted(worm_species))
        print(f"merged: {len(merged):,} proteins")
        print(merged.groupby(["tax_group7", "source"]).size().unstack(fill_value=0).to_string())
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    merged = build_merged()

    stats = []
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    panel(ax, merged, "tax_group7", "47 model-organism proteomes + Swiss-Prot (7 groups)",
          np.random.default_rng(0), stats, "merged")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"plddt_density_merged_7groups.{ext}", dpi=200)
    pd.DataFrame(stats).to_csv(out / "plddt_density_merged_7groups_stats.csv", index=False)
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    main()
