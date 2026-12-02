"""pLDDT vs MSA depth scatter for the merged 47 proteomes + Swiss-Prot set, in the style of
~/uniclust30_MSA/Refer_back_to folder_names_and_calculate_MSA_depth.ipynb (cell 44):
per-group colour and alpha, plants drawn last, overall linear fit with 95% CI, Spearman and Pearson.

x = AFDB raw MSA depth (msa_depths.csv); the 2024 figure used Neff/len from OpenProteinSet MSAs.
Two x scales: linear depth and log10(depth + 1). Each saved labelled and as a clean paper version
(no tick labels or legend, like the 2024 figure).

Usage: python plot_scatter_paper_style.py [--out /path/to/server_data/afdb_v6/figures]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from plot_merged_7groups import build_merged
from plot_plddt_density import BASE

PALETTE = {
    "Viridiplantae": "#0eb519", "Animalia": "#E41E26", "Fungi": "#F68A21", "Bacteria": "#3D5BA9",
    "Archaea": "#7f7f7f", "Protist": "#9467bd", "Parasitic Worms": "#8c564b",
}
ALPHA = {"Bacteria": 0.08, "Animalia": 0.08, "Archaea": 0.2, "Fungi": 0.12, "Protist": 0.2,
         "Parasitic Worms": 0.15, "Viridiplantae": 0.35}
DRAW_ORDER = ["Bacteria", "Archaea", "Animalia", "Fungi", "Protist", "Parasitic Worms", "Viridiplantae"]


def fit_line(x, y, grid):
    res = stats.linregress(x, y)
    n = len(x)
    resid = y - (res.intercept + res.slope * x)
    s = np.sqrt((resid ** 2).sum() / (n - 2))
    se = s * np.sqrt(1 / n + (grid - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    fit = res.intercept + res.slope * grid
    return fit, fit - 1.96 * se, fit + 1.96 * se, res


def draw(df, xcol, xlabel, xlim, xticks, out, tag, clean):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=200)
    rng = np.random.default_rng(0)
    for g in DRAW_ORDER:
        sub = df[df.tax_group7 == g]
        sub = sub.iloc[rng.permutation(len(sub))]
        ax.scatter(sub[xcol], sub.plddt_global, s=4, c=PALETTE[g], alpha=ALPHA[g], linewidths=0.1,
                   edgecolors="white", rasterized=True, label=f"{g} (n={len(sub):,})")
    x = df[xcol].to_numpy(float)
    y = df.plddt_global.to_numpy(float)
    grid = np.linspace(xlim[0], xlim[1], 200)
    fit, lo, hi, res = fit_line(x, y, grid)
    ax.fill_between(grid, lo, hi, color="#434343", alpha=0.25, lw=0)
    ax.plot(grid, fit, color="#434343", lw=3)
    rho, p_rho = stats.spearmanr(x, y)
    r, p_r = stats.pearsonr(x, y)
    ax.set_xlim(*xlim)
    ax.set_ylim(20, 100)
    ax.set_xticks(xticks)
    ax.set_yticks([20, 40, 60, 80, 100])
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", width=3, length=6)
    if clean:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    else:
        ax.set_xlabel(xlabel, fontsize=14)
        ax.set_ylabel("Global pLDDT (AFDB v6)", fontsize=14)
        ax.set_title(f"47 proteomes + Swiss-Prot (n={len(x):,}): Spearman rho={rho:.3f}, Pearson r={r:.3f}, "
                     f"linear fit slope={res.slope:.3g}", fontsize=11)
        leg = ax.legend(fontsize=9, markerscale=3, loc="lower right", frameon=False)
        for h in leg.legend_handles:
            h.set_alpha(1)
    fig.tight_layout()
    suffix = "_clean" if clean else ""
    fig.savefig(out / f"plddt_vs_msa_depth_scatter_{tag}{suffix}.png", dpi=700 if clean else 200)
    if not clean:
        fig.savefig(out / f"plddt_vs_msa_depth_scatter_{tag}.pdf", dpi=300)
    plt.close(fig)
    return {"x": xcol, "spearman_rho": rho, "spearman_p": p_rho, "pearson_r": r, "pearson_p": p_r,
            "slope": res.slope, "intercept": res.intercept, "r2": res.rvalue ** 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    df = build_merged(verbose=False)
    df = df[df.msa_raw_depth.notna()].copy()
    df["log10_depth"] = np.log10(df.msa_raw_depth + 1)
    results = []
    for clean in (False, True):
        results.append(draw(df, "msa_raw_depth", "MSA depth (AFDB, number of sequences)", (0, 20000),
                            [0, 5000, 10000, 15000, 20000], out, "linear", clean))
        results.append(draw(df, "log10_depth", "log10(MSA depth + 1)", (0, 4.4),
                            [0, 1, 2, 3, 4], out, "log10", clean))
    for r in results[:2]:
        print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
