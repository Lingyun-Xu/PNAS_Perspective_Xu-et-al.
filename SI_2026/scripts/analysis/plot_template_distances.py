#!/usr/bin/env python3
"""Three scatters, each with no-PDB / has-PDB / all panels.

1. pLDDT vs d_template_min
2. d_template_min vs d_nearest_asof
3. d_template_min vs d_nearest_now

Spearman is computed on the no-PDB panel. Plots 2 and 3 draw y = x.
Zero-template rows are omitted.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PALETTE = {
    "Viridiplantae": "#0eb519", "Animalia": "#E41E26", "Fungi": "#F68A21", "Bacteria": "#3D5BA9",
    "Archaea": "#7f7f7f", "Protist": "#9467bd", "Parasitic Worms": "#8c564b",
}
DRAW = ["Bacteria", "Archaea", "Animalia", "Fungi", "Protist", "Parasitic Worms", "Viridiplantae"]
ALPHA = {"Bacteria": 0.08, "Animalia": 0.08, "Archaea": 0.25, "Fungi": 0.15, "Protist": 0.25,
         "Parasitic Worms": 0.2, "Viridiplantae": 0.4}


def panel(ax, df, xcol, ycol, title, identity):
    rng = np.random.default_rng(0)
    for g in DRAW:
        sub = df[df.tax_group7 == g]
        if sub.empty:
            continue
        sub = sub.iloc[rng.permutation(len(sub))]
        ax.scatter(sub[xcol], sub[ycol], s=4, c=PALETTE[g], alpha=ALPHA[g], linewidths=0,
                   rasterized=True, label=f"{g} (n={len(sub):,})")
    x = df[xcol].to_numpy(float)
    y = df[ycol].to_numpy(float)
    rho = p = np.nan
    if len(df) >= 3:
        rho, p = stats.spearmanr(x, y)
    if identity and len(df):
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        ax.plot([lo, hi], [lo, hi], color="black", lw=1.2)
    ax.set_title(f"{title}\nn={len(df):,}  Spearman ρ={rho:.3f}  p={p:.2g}", fontsize=10)
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="best", markerscale=2)
    return {"panel": title, "x": xcol, "y": ycol, "n": len(df), "spearman": rho, "p": p}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.distances)
    zero = df[df.n_templates.fillna(0) == 0]
    df = df[df.n_templates.fillna(0) > 0].copy()
    (out / "zero_template_count.txt").write_text(f"zero_template_omitted\t{len(zero)}\nkept\t{len(df)}\n")
    specs = [
        ("plddt_vs_d_template_min", "d_template_min", "plddt_global", False),
        ("d_template_min_vs_d_nearest_asof", "d_nearest_asof", "d_template_min", True),
        ("d_template_min_vs_d_nearest_now", "d_nearest_now", "d_template_min", True),
    ]
    panels = {
        "no PDB": df[~df.in_pdb.astype(bool)],
        "has PDB": df[df.in_pdb.astype(bool)],
        "all": df,
    }
    rows = []
    for stem, xcol, ycol, identity in specs:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
        for ax, (name, sub) in zip(axes, panels.items()):
            use = sub.dropna(subset=[xcol, ycol])
            stat = panel(ax, use, xcol, ycol, name, identity)
            stat["figure"] = stem
            # The headline association is the no-PDB panel.
            stat["headline"] = name == "no PDB"
            rows.append(stat)
        fig.tight_layout()
        fig.savefig(out / f"{stem}.png", dpi=200)
        fig.savefig(out / f"{stem}.pdf")
        plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "spearman.tsv", sep="\t", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
