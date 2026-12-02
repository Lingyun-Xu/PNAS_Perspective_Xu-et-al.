#!/usr/bin/env python3
"""Main-text Fig. 3 (panels a-c, and the six-panel version that was Fig. S13 of an earlier SI draft) redrawn in the style of the main-text Fig. 3 scripts (analysis server,
/path/to/server_data/cluster_copy/redo_PDB/Plant_vs_redoPDB_distance_cal/redo_all_distance_021125/
AF2_species_vs_050124PDB_exclude_4yearplants250117/): density maps as density_plot_for_a_specific_round.py
(free-energy contours, 200 x 200 bins over x 0-6 and y 2-7, levels 0-6, custom colour map), differences as
density_difference_plot_w_or_wo_cryplants.py (150 x 150 bins, levels -6 to 6, seismic). No labels, tick labels or
colour bars on the panels, as in the originals; the colour bars are drawn separately (*_colorbar_*.png).
Data (definitions of the selection; SI Section 3):
  candidate pool  the 179,596 unique sequences of the 182,501 AFDB v6 plant proteins without a PDB structure
  x  ESM-2 distance from a candidate to the closest sequence of the reference library (raw minimum)
  y  mean ESM-2 distance from the candidate to all 179,596 candidates (round 0 of the selection)
  Fig. 3a  pool vs September 2026 PDB without the 3,825 pdb3825 sequences (182,998 sequences)
  Fig. 3b  pool vs September 2026 PDB (186,823)
  Fig. 3c  pool minus sel3800 (175,796) vs September 2026 PDB plus the 3,800 sel3800 proteins
           (distance to sel3800 from pool_to_sel3800.py on the cluster)
  S13 A-C  the 175,537 candidates selected in no arm vs the baseline (PDB without pdb3825), the baseline + the 3,825
           pdb3825 sequences (= complete PDB) and the baseline + the 3,800 proteins selected on the baseline library
  S13 D, E density differences B - A and C - A; S13 F share of candidates brought closer by at least x (cumulative;
           step 0.005)
Usage: python fig3_s13_panels.py <SI_2026/datasets> <pool_to_sel3800.npz> <output root>
       python fig3_s13_panels.py --s13f <SI_2026/datasets> <output root>      (S13 F only)"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

darker =('#aa9447', '#bba65d', '#cdbd86', '#d8cca2', '#e4dbbe')
purple = ('#6247aa', '#815ac0', '#a06cd5', '#b185db', '#d2b7e5')
blue = ('#2c7da0', '#468faf', '#61a5c2', '#89c2d9', '#a9d6e5')
green = ('#718355', '#87986a', '#97a97c', '#a3b18a', '#cfe1b9')
orange = ('#ffb700', '#ffc300', '#ffd000', '#ffdd00', '#ffea00')
red = ('#f25c54', '#f27059', '#f4845f', '#f79d65', '#f7b267')
larger = ('#f8be7f', '#fbd7b0', '#fbddb0', '#fbeab0', '#fcf0c8')
anh_colors = larger + red + orange + green + blue + purple
custom_cmap = ListedColormap(anh_colors)
VMAX = 6
LINE_COLORS = {"real": "#000000", "ai": "#D95F02"}     # S13 F only


def free_energy_plot(x, y, ax, vmax=6, cmap=None):
    """density_plot_for_a_specific_round.py: -log of the binned density, relative to its minimum"""
    hist = np.histogram2d(x, y, bins=[200, 200], range=[[0, 6], [2, 7]], density=True)
    prob_density, xedge, yedge = hist
    free_energy = -np.log(prob_density * (xedge[1] - xedge[0]) * (yedge[1] - yedge[0]))
    free_energy[np.isinf(free_energy)] = np.nan
    delta_free_energy = free_energy - np.nanmin(free_energy)
    xx = [(xedge[i] + xedge[i + 1]) / 2 for i in range(len(xedge) - 1)]
    yy = [(yedge[i] + yedge[i + 1]) / 2 for i in range(len(yedge) - 1)]
    levels = np.linspace(0, vmax, vmax * 5 + 1)
    return ax.contourf(xx, yy, delta_free_energy.T, levels, vmin=0.0, vmax=vmax, cmap=cmap)


def free_energy_plot_difference(x1, y1, x2, y2, ax, vmax=6, cmap="seismic"):
    """density_difference_plot_w_or_wo_cryplants.py: dataset 1 minus dataset 2"""
    hist1 = np.histogram2d(x1, y1, bins=[150, 150], range=[[0, 6], [2, 7]], density=True)
    hist2 = np.histogram2d(x2, y2, bins=[150, 150], range=[[0, 6], [2, 7]], density=True)
    xedge, yedge = hist1[1], hist1[2]
    area = (xedge[1] - xedge[0]) * (yedge[1] - yedge[0])
    with np.errstate(divide="ignore"):
        f1 = -np.log(hist1[0] * area)
        f2 = -np.log(hist2[0] * area)
    f1[np.isinf(f1)] = np.nan
    f2[np.isinf(f2)] = np.nan
    d1 = f1 - np.nanmin(f1)
    d2 = f2 - np.nanmin(f2)
    m1, m2 = np.isnan(d1), np.isnan(d2)
    d1 = np.where(m1 & ~m2, vmax, d1)
    d2 = np.where(m2 & ~m1, vmax, d2)
    xx = [(xedge[i] + xedge[i + 1]) / 2 for i in range(len(xedge) - 1)]
    yy = [(yedge[i] + yedge[i + 1]) / 2 for i in range(len(yedge) - 1)]
    levels = np.linspace(-vmax, vmax, vmax * 10 + 1)
    return ax.contourf(xx, yy, (d1 - d2).T, levels, vmin=-vmax, vmax=vmax, cmap=cmap)


def frame(ax):
    for side in ["top", "bottom", "left", "right"]:
        ax.spines[side].set_linewidth(5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, 6)
    ax.set_ylim(2, 7)
    ax.set_xticks(list(range(0, 7)))
    ax.set_yticks(list(range(2, 8)))
    ax.tick_params(axis="both", width=5, length=6)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelbottom=False)
    ax.tick_params(axis="y", labelleft=False)


def density(x, y, path):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=700)
    frame(ax)
    free_energy_plot(np.asarray(x, float), np.asarray(y, float), ax=ax, cmap=custom_cmap, vmax=VMAX)
    plt.savefig(path, dpi=700, bbox_inches="tight")
    plt.close(fig)


def difference(x1, y1, x2, y2, path):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=700)
    frame(ax)
    free_energy_plot_difference(np.asarray(x1, float), np.asarray(y1, float), np.asarray(x2, float),
                                np.asarray(y2, float), ax=ax, cmap="seismic", vmax=VMAX)
    plt.savefig(path, dpi=700, bbox_inches="tight")
    plt.close(fig)


def colorbar(kind, path):
    """stand-alone vertical colour bar, taken from a contourf with the panels' levels and colour map so that every
    colour step is the same as in the panels (ticks without labels)"""
    if kind == "free":
        levels, cmap, vmin, ticks = np.linspace(0, VMAX, VMAX * 5 + 1), custom_cmap, 0.0, list(range(0, VMAX + 1))
    else:
        levels, cmap, vmin, ticks = (np.linspace(-VMAX, VMAX, VMAX * 10 + 1), "seismic", -VMAX,
                                     list(range(-VMAX, VMAX + 1, 2)))
    tmp, tax = plt.subplots()
    gx, gy = np.meshgrid(np.linspace(0, 1, 2), np.linspace(vmin, VMAX, 400))
    cf = tax.contourf(gx, gy, gy, levels, vmin=vmin, vmax=VMAX, cmap=cmap)
    fig, ax = plt.subplots(figsize=(0.9, 8), dpi=700)
    cb = fig.colorbar(cf, cax=ax, ticks=ticks)
    cb.ax.tick_params(width=3, length=6, labelleft=False, labelright=False)
    cb.outline.set_linewidth(3)
    plt.savefig(path, dpi=700, bbox_inches="tight")
    plt.close(fig)
    plt.close(tmp)


def summary(name, x, y, base=None):
    x = np.asarray(x, float)
    r = {"panel": name, "n": len(x), "median x": float(np.median(x)), "x <= 1.7 %": float((x <= 1.7).mean() * 100),
         "x <= 1.9 %": float((x <= 1.9).mean() * 100), "median y": float(np.median(y)),
         "outside x 0-6 or y 2-7": int(((x < 0) | (x > 6) | (np.asarray(y) < 2) | (np.asarray(y) > 7)).sum())}
    if base is not None:
        gain = np.asarray(base, float) - x
        r.update({"closer than reference panel": int((gain > 1e-4).sum()),
                  "closer %": float((gain > 1e-4).mean() * 100),
                  "closer by >= 0.5 %": float((gain >= 0.5).mean() * 100),
                  "closer by >= 1.0 %": float((gain >= 1.0).mean() * 100),
                  "median decrease among closer": float(np.median(gain[gain > 1e-4])) if (gain > 1e-4).any() else 0.0})
    return r


def share_closer(base, x, grid):
    """% of candidates whose distance decreases by more than 0 (first point) or by at least each grid value (the first
    version of S13 F)"""
    gain = base - x
    return [(gain > 1e-4).mean() * 100] + [(gain >= g).mean() * 100 for g in grid[1:]]


S13F_GRID = np.linspace(0, 2.0, 401)       # decrease values of S13 F, step 0.005 (first version: 0.01)
S13F_LW = 8                                # curve width of S13F.png (axes 5); 3 until 13 Nov 2026


def s13f_draw(ax, base, real, ai, lw=3, labels=("Real (pdb3825)", "AI-selected (sel3800)")):
    """S13 F (first version, with a finer step): % of all evaluated
    candidates whose nearest-template distance decreases by at least each value of S13F_GRID (first point: any
    decrease > 0), for the real (pdb3825) and the AI-selected (sel3800) additions. The curve is cumulative at any step
    size: each point counts the candidates brought closer by that much or more"""
    out = {}
    for x, key, label in ((real, "real", labels[0]), (ai, "ai", labels[1])):
        share = share_closer(base, x, S13F_GRID)
        ax.plot(S13F_GRID, share, color=LINE_COLORS[key], lw=lw, label=label)
        out[key] = share
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 40)
    return out


def s13f_panel(base, real, ai, OS, ROOT):
    """unlabelled S13F.png in the style of the other panels and statistics/S13F_curve.tsv"""
    fig = plt.figure(figsize=(12, 8), dpi=700)
    ax = plt.gca()
    out = s13f_draw(ax, base, real, ai, lw=S13F_LW)
    for side in ["top", "bottom", "left", "right"]:
        ax.spines[side].set_linewidth(5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks([0, 0.5, 1.0, 1.5, 2.0], [])
    plt.yticks([0, 10, 20, 30, 40], [])
    plt.tick_params(axis="both", width=5, length=6)
    plt.tight_layout()
    plt.savefig(OS / "S13F.png", dpi=700)
    plt.close(fig)
    pd.DataFrame({"decrease at least": S13F_GRID, "real pdb3825 %": out["real"], "AI-selected %": out["ai"]}).to_csv(
        ROOT / "statistics" / "S13F_curve.tsv", sep="\t", index=False)


def main():
    D, NPZ, ROOT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    O3, OS = ROOT / "Fig3", ROOT / "FigS13"
    O3.mkdir(parents=True, exist_ok=True)
    OS.mkdir(parents=True, exist_ok=True)
    # ------------------------------------------------------------ Fig. 3a-c
    pool = pd.read_csv(D / "Dataset_S12_source_data_SI_figures/FigS11/candidate_pool_round0.tsv.gz", sep="\t")
    z = np.load(NPZ, allow_pickle=False)
    d_sel, is_sel, seq_ids = z["d_to_sel3800"], z["is_sel3800"], z["seq_id"]
    assert len(pool) == len(d_sel) == 179596 and int(is_sel.sum()) == 3800
    ev = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS13/evaluation_distances.parquet")
    assert (seq_ids[ev.pool_position.to_numpy()] == ev.seq_id.astype(str).to_numpy()).all(), "pool order differs"
    x_base = pool.d_nearest_without_pdb3825.to_numpy(float)
    x_full = pool.d_nearest_complete.to_numpy(float)
    y = pool.d_average_homolog.to_numpy(float)
    keep = ~is_sel
    x_plus = np.minimum(x_full, d_sel.astype(float))[keep]
    chk = pd.Series(np.minimum(x_full, d_sel.astype(float))[ev.pool_position.to_numpy()])
    assert np.allclose(chk.to_numpy(), ev.full_plus_sel3800.to_numpy(float), atol=1e-3)
    density(x_base, y, O3 / "Fig3a.png")
    density(x_full, y, O3 / "Fig3b.png")
    density(x_plus, y[keep], O3 / "Fig3c.png")
    difference(x_full, y, x_base, y, O3 / "Fig3d.png")                  # 3d = 3b minus 3a
    difference(x_plus, y[keep], x_base, y, O3 / "Fig3e.png")            # 3e = 3c minus 3a
    colorbar("free", O3 / "Fig3_colorbar_free_energy.png")
    colorbar("diff", O3 / "Fig3_colorbar_difference.png")
    rows = [summary("3a pool vs PDB without pdb3825", x_base, y),
            summary("3b pool vs September 2026 PDB", x_full, y, base=x_base),
            summary("3c pool minus sel3800 vs PDB + sel3800", x_plus, y[keep], base=x_full[keep]),
            summary("3c vs 3a (same 175,796 candidates)", x_plus, y[keep], base=x_base[keep])]
    pd.DataFrame({"pool_position": np.flatnonzero(keep), "seq_id": seq_ids[keep],
                  "d_nearest_complete_plus_sel3800": x_plus, "d_average_homolog": y[keep]}).to_csv(
        ROOT / "data" / "Fig3c_pool_minus_sel3800.tsv.gz", sep="\t", index=False, float_format="%.6g")

    # ------------------------------------------------------------ S13 A-F
    base, real, ai, hom = (ev[k].to_numpy(float) for k in ("base_3800", "real_3800", "ai_3800", "d_average_homolog"))
    for x, letter in ((base, "A"), (real, "B"), (ai, "C")):
        density(x, hom, OS / f"S13{letter}.png")
    difference(real, hom, base, hom, OS / "S13D.png")
    difference(ai, hom, base, hom, OS / "S13E.png")
    colorbar("free", OS / "S13_colorbar_free_energy.png")
    colorbar("diff", OS / "S13_colorbar_difference.png")
    s13f_panel(base, real, ai, OS, ROOT)
    rows += [summary("S13A baseline (PDB without pdb3825)", base, hom),
             summary("S13B baseline + pdb3825", real, hom, base=base),
             summary("S13C baseline + 3,800 AI-selected", ai, hom, base=base)]
    S = pd.DataFrame(rows)
    S.to_csv(ROOT / "statistics" / "fig3_s13_summary.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))


def s13f_only():
    """python fig3_s13_panels.py --s13f <SI_2026/datasets> <output root>: S13F.png and its table only"""
    D, ROOT = Path(sys.argv[2]), Path(sys.argv[3])
    ev = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS13/evaluation_distances.parquet")
    base, real, ai = (ev[k].to_numpy(float) for k in ("base_3800", "real_3800", "ai_3800"))
    s13f_panel(base, real, ai, ROOT / "FigS13", ROOT)
    print("S13F.png and statistics/S13F_curve.tsv written", flush=True)


if __name__ == "__main__":
    s13f_only() if sys.argv[1] == "--s13f" else main()
