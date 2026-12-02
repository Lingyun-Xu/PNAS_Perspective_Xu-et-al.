"""Cross-kingdom pLDDT density plots (AFDB v6): 47 model-organism proteomes and Swiss-Prot.

Version A: 47 proteomes in 7 groups (Parasitic Worms split from Animalia); Swiss-Prot in 6 groups
           (a lifestyle split is not defined by taxonomy).
Version B: finer split, Animalia -> Vertebrata / Arthropoda / Nematoda / Platyhelminthes / Other Metazoa.
Proteins modelled as overlapping fragments (215 long human proteins, never in the Swiss-Prot tar) are
excluded so both panels contain only full-length single models.

Usage: python plot_plddt_density.py [--out /path/to/server_data/afdb_v6/figures]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import gaussian_kde

BASE = Path("/path/to/server_data/afdb_v6")
COLS = ["afdb_entry_id", "db_accession", "plddt_global", "proteome_tar", "organism_scientific",
        "length", "msa_raw_depth", "tax_group6", "tax_group7", "tax_group_fine"]
COLORS = {
    "Archaea": "#7f7f7f", "Bacteria": "#1f77b4", "Protist": "#9467bd", "Fungi": "#ff7f0e",
    "Animalia": "#d62728", "Parasitic Worms": "#8c564b", "Viridiplantae": "#2ca02c",
    "Vertebrata": "#d62728", "Arthropoda": "#e377c2", "Nematoda": "#8c564b",
    "Platyhelminthes": "#bcbd22", "Other Metazoa": "#17becf",
}
ORDER = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Vertebrata", "Arthropoda", "Nematoda",
         "Platyhelminthes", "Other Metazoa", "Parasitic Worms", "Viridiplantae"]
GRID = np.linspace(0, 100, 501)
MAX_KDE = 60000


def load(name):
    df = pq.read_table(BASE / name, columns=COLS).to_pandas()
    fragmented = set(df.loc[~df.afdb_entry_id.str.endswith("-F1"), "db_accession"])
    df = df[~df.db_accession.isin(fragmented)]
    df["proteome"] = df.proteome_tar.str.extract(r"_([A-Z0-9]+)_v6")[0]
    return df


def density(values, rng):
    v = values if len(values) <= MAX_KDE else rng.choice(values, MAX_KDE, replace=False)
    return gaussian_kde(v, bw_method=0.08)(GRID)


def panel(ax, df, col, title, rng, stats, label):
    for g in [g for g in ORDER if g in set(df[col].dropna())]:
        sub = df[df[col] == g]
        vals = sub.plddt_global.to_numpy(dtype=float)
        med = float(np.median(vals))
        n_prot = sub.proteome.nunique() if label == "47 proteomes" else None
        extra = f", {n_prot} proteomes" if n_prot else ""
        ax.plot(GRID, density(vals, rng), color=COLORS[g], lw=1.8,
                label=f"{g} (n={len(vals):,}{extra}; median {med:.1f})")
        ax.axvline(med, color=COLORS[g], lw=0.8, ls="--", alpha=0.7)
        stats.append({"dataset": label, "scheme": col, "group": g, "n_proteins": len(vals),
                      "n_proteomes": n_prot, "median_plddt": round(med, 2),
                      "mean_plddt": round(float(vals.mean()), 2),
                      "frac_lt70": round(float((vals < 70).mean()), 4)})
    for x in (50, 70, 90):
        ax.axvline(x, color="k", lw=0.5, alpha=0.3)
    ax.set_xlim(20, 100)
    ax.set_xlabel("Global pLDDT (AFDB v6, per-residue mean)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    prot = load("AF2_48_proteomes_v6.parquet")
    sp = load("AF2_swissprot_v6.parquet")
    sp = sp[sp.tax_group6 != "Other"]
    stats = []
    versions = {
        "A_7groups": [("tax_group7", prot, "47 model-organism proteomes (7 groups)", "47 proteomes"),
                      ("tax_group6", sp, "Swiss-Prot (6 groups)", "Swiss-Prot")],
        "B_fine": [("tax_group_fine", prot, "47 model-organism proteomes (fine split)", "47 proteomes"),
                   ("tax_group_fine", sp, "Swiss-Prot (fine split)", "Swiss-Prot")],
    }
    for tag, panels in versions.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
        for ax, (col, df, title, label) in zip(axes, panels):
            panel(ax, df, col, title, rng, stats, label)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"plddt_density_{tag}.{ext}", dpi=200)
        plt.close(fig)
    pd.DataFrame(stats).to_csv(out / "plddt_density_group_stats.csv", index=False)
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    main()
