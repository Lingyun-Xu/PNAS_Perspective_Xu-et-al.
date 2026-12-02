#!/usr/bin/env python3
"""AF2 global pLDDT versus the stored ESM Atlas (ESMFold) mean pLDDT.

A null Atlas score means the server has no stored structure. Those proteins
are counted and left off the scatter. Nothing is imputed.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/path/to/server_data/esm_atlas_plddt")
OUT = ROOT / "figures"
PALETTE = {
    "Viridiplantae": "#0eb519", "Animalia": "#E41E26", "Fungi": "#F68A21", "Bacteria": "#3D5BA9",
    "Archaea": "#7f7f7f", "Protist": "#9467bd", "Parasitic Worms": "#8c564b",
}
ALPHA = {"Bacteria": 0.08, "Animalia": 0.08, "Archaea": 0.2, "Fungi": 0.12, "Protist": 0.2,
         "Parasitic Worms": 0.15, "Viridiplantae": 0.35}
DRAW_ORDER = ["Bacteria", "Archaea", "Animalia", "Fungi", "Protist", "Parasitic Worms", "Viridiplantae"]


def load_scores():
    rows = []
    with (ROOT / "scores.jsonl").open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    scores = pd.DataFrame(rows)
    return scores.drop_duplicates("sequence_hash", keep="last")


def fit_line(x, y, grid):
    res = stats.linregress(x, y)
    n = len(x)
    resid = y - (res.intercept + res.slope * x)
    s = np.sqrt((resid ** 2).sum() / (n - 2))
    se = s * np.sqrt(1 / n + (grid - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    fit = res.intercept + res.slope * grid
    return fit, fit - 1.96 * se, fit + 1.96 * se, res


def draw(df, out, clean):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=200)
    rng = np.random.default_rng(0)
    present = [group for group in DRAW_ORDER if (df.tax_group7 == group).any()]
    extra = sorted(set(df.tax_group7.dropna()) - set(present))
    for group in extra:
        PALETTE.setdefault(group, "#666666")
        ALPHA.setdefault(group, 0.2)
    for group in present + extra:
        sub = df[df.tax_group7 == group]
        sub = sub.iloc[rng.permutation(len(sub))]
        ax.scatter(sub.esm_plot, sub.plddt_global, s=5, c=PALETTE[group], alpha=ALPHA[group],
                   linewidths=0, rasterized=True, label=f"{group} (n={len(sub):,})")
    x = df.esm_plddt.to_numpy(float)
    y = df.plddt_global.to_numpy(float)
    grid = np.linspace(0, 100, 200)
    fit, lo, hi, res = fit_line(x, y, grid)
    ax.plot([0, 100], [0, 100], color="#b0b0b0", lw=1.5, zorder=3)
    ax.fill_between(grid, lo, hi, color="#434343", alpha=0.25, lw=0, zorder=4)
    ax.plot(grid, fit, color="#434343", lw=3, zorder=5)
    rho, p_rho = stats.spearmanr(x, y)
    r, p_r = stats.pearsonr(x, y)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", width=3, length=6)
    if clean:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    else:
        ax.set_xlabel("ESMFold mean pLDDT (identical scores spread by half a point)", fontsize=14)
        ax.set_ylabel("Global pLDDT (AlphaFold DB v6)", fontsize=14)
        ax.set_title(f"Stored ESM Atlas structures only (n={len(df):,}): "
                     f"Spearman rho={rho:.3f}, Pearson r={r:.3f}", fontsize=11)
        leg = ax.legend(fontsize=9, markerscale=3, loc="lower right", frameon=False)
        for handle in leg.legend_handles:
            handle.set_alpha(1)
    fig.tight_layout()
    suffix = "_clean" if clean else ""
    fig.savefig(out / f"plddt_af2_vs_esmfold{suffix}.png", dpi=700 if clean else 200)
    if not clean:
        fig.savefig(out / f"plddt_af2_vs_esmfold.pdf", dpi=300)
    plt.close(fig)
    return rho, p_rho, r, p_r, res


def draw_simple(df, out):
    """Plain scatter. Coordinates are the stored scores, Atlas values multiplied by 100."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    rng = np.random.default_rng(1)
    df = df.iloc[rng.permutation(len(df))]
    ax.scatter(
        df.esm_plddt, df.plddt_global, s=3,
        c=df.tax_group7.map(PALETTE).fillna("#666666"),
        alpha=0.3, linewidths=0,
    )
    handles = []
    for group in DRAW_ORDER:
        n = int((df.tax_group7 == group).sum())
        if n == 0:
            continue
        handles.append(ax.scatter([], [], s=12, c=PALETTE[group], linewidths=0, label=f"{group} (n={n:,})"))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("ESMFold mean pLDDT")
    ax.set_ylabel("AlphaFold global pLDDT")
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "plddt_af2_vs_esmfold.png", dpi=200)
    fig.savefig(out / "plddt_af2_vs_esmfold.pdf")
    plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--simple", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = pd.read_csv(ROOT / "hashes.tsv", sep="\t",
                         dtype={"sequence_hash": str, "db_accession": str, "tax_group7": str})
    scores = load_scores()
    scores["mean_plddt"] = pd.to_numeric(scores.mean_plddt, errors="coerce")
    fetched = set(scores.sequence_hash)
    df = hashes.merge(scores[["sequence_hash", "mean_plddt"]], on="sequence_hash", how="left")
    finite = df.mean_plddt.dropna()
    scale = 100.0 if len(finite) and float(finite.max()) <= 1.5 else 1.0
    df["esm_plddt"] = df.mean_plddt * scale
    plotted = df[df.esm_plddt.notna() & df.plddt_global.notna()].copy()
    unique = np.sort(plotted.esm_plddt.unique())
    gaps = np.diff(unique)
    gaps = gaps[gaps > 1e-6]
    step = float(np.median(gaps)) if len(gaps) else 1.0
    # Most stored scores fall on a 1-point grid. A spread of half a point
    # fills that grid so repeated scores do not draw a vertical line.
    half = 0.5
    plotted["esm_plot"] = plotted.esm_plddt + np.random.default_rng(0).uniform(-half, half, len(plotted))
    plotted["esm_plot"] = plotted.esm_plot.clip(0, 100)
    print(f"proteins {len(hashes):,}", flush=True)
    print(f"esm_unique {len(unique):,}  reporting_step {step:g}  display_jitter ±{half:g}", flush=True)
    print(plotted.esm_plddt.round(2).value_counts().head(8).to_string(), flush=True)
    print(f"fetched_hashes {hashes.sequence_hash.isin(fetched).sum():,}", flush=True)
    print(f"stored_esmfold {len(plotted):,}", flush=True)
    print(f"no_stored_structure {int(df.mean_plddt.isna().sum()):,}", flush=True)
    print(f"scale_multiplier {scale:g}", flush=True)
    print(f"exact_unique_esm {plotted.esm_plddt.nunique():,}", flush=True)
    print("examples", plotted.esm_plddt.head(8).tolist(), flush=True)
    if args.simple:
        draw_simple(plotted, OUT)
        print("PLOT_DONE", flush=True)
        return
    rows = []
    for kind, name, sub in ([("all", "all", plotted)]
                            + [("group", group, sub) for group, sub in plotted.groupby("tax_group7")]):
        rho, p_rho = stats.spearmanr(sub.esm_plddt, sub.plddt_global)
        r, p_r = stats.pearsonr(sub.esm_plddt, sub.plddt_global)
        rows.append({
            "subset": kind, "name": name, "n": len(sub),
            "spearman_rho": round(float(rho), 4), "spearman_p": float(p_rho),
            "pearson_r": round(float(r), 4), "pearson_p": float(p_r),
            "median_af2": round(float(sub.plddt_global.median()), 2),
            "median_esmfold": round(float(sub.esm_plddt.median()), 2),
        })
    corr = pd.DataFrame(rows)
    corr.to_csv(OUT / "plddt_af2_vs_esmfold_correlations.tsv", sep="\t", index=False)
    print(corr.to_string(index=False), flush=True)
    draw(plotted, OUT, clean=False)
    draw(plotted, OUT, clean=True)
    draw_raw(plotted, OUT)
    print("PLOT_DONE", flush=True)


def draw_raw(df, out):
    """Every stored pair at its reported coordinates. No spread and no bins."""
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    rng = np.random.default_rng(1)
    df = df.iloc[rng.permutation(len(df))]
    colors = df.tax_group7.map(PALETTE).fillna("#666666")
    ax.scatter(df.esm_plddt, df.plddt_global, s=2, c=colors, alpha=0.4,
               linewidths=0, marker="o", rasterized=False)
    handles = []
    for group in DRAW_ORDER:
        n = int((df.tax_group7 == group).sum())
        if n == 0:
            continue
        handles.append(ax.scatter([], [], s=12, c=PALETTE[group], linewidths=0,
                                  label=f"{group} (n={n:,})"))
    x = df.esm_plddt.to_numpy(float)
    y = df.plddt_global.to_numpy(float)
    ax.plot([0, 100], [0, 100], color="#b0b0b0", lw=1.2, zorder=3)
    rho, _p_rho = stats.spearmanr(x, y)
    r, _p_r = stats.pearsonr(x, y)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", width=3, length=6)
    ax.set_xlabel("ESMFold mean pLDDT (reported value)", fontsize=14)
    ax.set_ylabel("Global pLDDT (AlphaFold DB v6)", fontsize=14)
    ax.set_title(f"Reported scores, no spread (n={len(df):,}): "
                 f"Spearman rho={rho:.3f}, Pearson r={r:.3f}", fontsize=11)
    leg = ax.legend(handles=handles, fontsize=9, loc="lower right", frameon=False)
    for handle in leg.legend_handles:
        handle.set_alpha(1)
    fig.tight_layout()
    fig.savefig(out / "plddt_af2_vs_esmfold_raw.png", dpi=300)
    fig.savefig(out / "plddt_af2_vs_esmfold_raw.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
