#!/usr/bin/env python3
"""Scatter and free-energy difference for plant homologous vs nearest PDB distance.

The difference uses the same 2D-histogram free energy as
density_difference_plot.py. The baseline is every current PDB embedding.
The comparison removes the post-2021-02-03 plant sequences.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6/distances/plant_library")
GREEN = "#0eb519"


def limits(x, y):
    xmax = float(np.nanpercentile(x, 99.9))
    ymin = float(np.nanpercentile(y, 0.1))
    ymax = float(np.nanpercentile(y, 99.9))
    if xmax <= 6.2 and 1.5 <= ymin and ymax <= 7.2:
        return (0.0, 6.0), (2.0, 7.0)
    return (0.0, xmax * 1.05), (max(0.0, ymin * 0.9), ymax * 1.05)


def free_energy_difference(x1, y1, x2, y2, ax, xlim, ylim, vmax=6):
    hist1 = np.histogram2d(x1, y1, bins=[150, 150], range=[xlim, ylim], density=True)
    hist2 = np.histogram2d(x2, y2, bins=[150, 150], range=[xlim, ylim], density=True)
    xedge, yedge = hist1[1], hist1[2]
    area = (xedge[1] - xedge[0]) * (yedge[1] - yedge[0])
    free1 = -np.log(hist1[0] * area)
    free2 = -np.log(hist2[0] * area)
    free1[np.isinf(free1)] = np.nan
    free2[np.isinf(free2)] = np.nan
    delta1 = free1 - np.nanmin(free1)
    delta2 = free2 - np.nanmin(free2)
    nan1 = np.isnan(delta1)
    nan2 = np.isnan(delta2)
    delta1 = np.where(nan1 & ~nan2, vmax, delta1)
    delta2 = np.where(nan2 & ~nan1, vmax, delta2)
    comparison = delta1 - delta2
    xx = (xedge[:-1] + xedge[1:]) / 2
    yy = (yedge[:-1] + yedge[1:]) / 2
    levels = np.linspace(-vmax, vmax, vmax * 10 + 1)
    return ax.contourf(xx, yy, comparison.T, levels, vmin=-vmax, vmax=vmax, cmap="seismic")


def style(ax):
    for side in ("top", "bottom", "left", "right"):
        ax.spines[side].set_linewidth(1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=1.2, length=4)


def main():
    df = pd.read_parquet(ROOT / "plant_library_distances.parquet")
    n_excl = sum(1 for line in (ROOT / "excluded_embed_ids.txt").read_text().splitlines() if line.strip())
    excl_label = f"{n_excl:,}"
    use = df[np.isfinite(df.d_homolog) & np.isfinite(df.d_nearest_now) & np.isfinite(df.d_nearest_excl)].copy()
    n = len(use)
    x_all = use.d_nearest_now.to_numpy(float)
    x_ex = use.d_nearest_excl.to_numpy(float)
    y = use.d_homolog.to_numpy(float)
    xlim, ylim = limits(np.concatenate([x_all, x_ex]), y)
    changed = int((x_ex > x_all + 1e-3).sum())
    print(f"plotted {n:,} xlim {xlim} ylim {ylim} nearest_increased {changed:,}", flush=True)
    print(f"median homolog {np.median(y):.3f} nearest_all {np.median(x_all):.3f} nearest_excl {np.median(x_ex):.3f}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), sharex=True, sharey=True)
    panels = (
        (axes[0], x_all, "All current PDB embeddings"),
        (axes[1], x_ex, f"PDB without the {excl_label} later plant sequences"),
    )
    for ax, x, title in panels:
        ax.scatter(x, y, s=3, c=GREEN, alpha=0.12, linewidths=0, rasterized=True)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Nearest PDB distance")
        ax.set_title(title)
        style(ax)
    axes[0].set_ylabel("Average homologous distance")
    fig.suptitle(f"AFDB v6 Viridiplantae (n={n:,})", y=1.02)
    fig.tight_layout()
    fig.savefig(ROOT / "homolog_vs_nearest_scatter.png", dpi=200, bbox_inches="tight")
    fig.savefig(ROOT / "homolog_vs_nearest_scatter.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    cf = free_energy_difference(x_ex, y, x_all, y, ax, xlim, ylim)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Nearest PDB distance")
    ax.set_ylabel("Average homologous distance")
    ax.set_title(f"Without the {excl_label} minus all PDB")
    style(ax)
    bar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("Free-energy difference")
    fig.tight_layout()
    fig.savefig(ROOT / "homolog_vs_nearest_density_difference.png", dpi=200, bbox_inches="tight")
    fig.savefig(ROOT / "homolog_vs_nearest_density_difference.pdf", bbox_inches="tight")
    plt.close(fig)
    summary = ROOT / "summary.txt"
    summary.write_text(
        f"n {n}\n"
        f"median_homolog {np.median(y):.6f}\n"
        f"median_nearest_all {np.median(x_all):.6f}\n"
        f"median_nearest_excl {np.median(x_ex):.6f}\n"
        f"nearest_increased {changed}\n"
        f"xlim {xlim[0]:.4f} {xlim[1]:.4f}\n"
        f"ylim {ylim[0]:.4f} {ylim[1]:.4f}\n"
    )
    print("PLOT_DONE", flush=True)


if __name__ == "__main__":
    main()
