#!/usr/bin/env python3
"""AF2 global pLDDT versus full-precision ESM Atlas means.

scores_precise.jsonl holds the refetched means. The 63 scores that were
already full precision stay in scores.jsonl and are added here. Values are
on a 0-1 scale and are multiplied by 100. Points are drawn at the reported
coordinates. The earlier two-decimal figures are not overwritten.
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
DRAW_ORDER = ["Bacteria", "Archaea", "Animalia", "Fungi", "Protist", "Parasitic Worms", "Viridiplantae"]


def read_jsonl(path):
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def load_means():
    precise = read_jsonl(ROOT / "scores_precise.jsonl")
    stored = read_jsonl(ROOT / "scores.jsonl")
    stored = stored[stored["source"].notna() & (stored["source"].astype(str) != "")]
    both = pd.concat([precise, stored], ignore_index=True)
    both["mean_plddt"] = pd.to_numeric(both["mean_plddt"], errors="coerce")
    both = both.dropna(subset=["sequence_hash", "mean_plddt"])
    both = both.drop_duplicates("sequence_hash", keep="first")
    return both


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = pd.read_csv(
        ROOT / "hashes.tsv", sep="\t",
        dtype={"sequence_hash": str, "db_accession": str, "tax_group7": str},
    )
    scores = load_means()
    finite = scores.mean_plddt.dropna()
    scale = 100.0 if len(finite) and float(finite.max()) <= 1.5 else 1.0
    scores["esm_plddt"] = scores.mean_plddt * scale
    df = hashes.merge(scores[["sequence_hash", "esm_plddt"]], on="sequence_hash", how="left")
    plotted = df[df.esm_plddt.notna() & df.plddt_global.notna()].copy()
    print(f"precise_plus_prior {len(scores):,}", flush=True)
    print(f"plotted {len(plotted):,}  scale {scale:g}  unique {plotted.esm_plddt.nunique():,}", flush=True)
    print(f"no_stored_structure {int(df.esm_plddt.isna().sum()):,}", flush=True)
    print("examples", plotted.esm_plddt.head(6).round(4).tolist(), flush=True)

    rows = []
    pieces = [("all", "all", plotted)] + [("group", group, sub) for group, sub in plotted.groupby("tax_group7")]
    for kind, name, sub in pieces:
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
    corr_path = OUT / "plddt_af2_vs_esmfold_precise_correlations.tsv"
    corr.to_csv(corr_path, sep="\t", index=False)
    print(corr.to_string(index=False), flush=True)

    rng = np.random.default_rng(1)
    drawn = plotted.iloc[rng.permutation(len(plotted))]
    fig, ax = plt.subplots(figsize=(12, 8), dpi=200)
    ax.scatter(
        drawn.esm_plddt, drawn.plddt_global, s=2,
        c=drawn.tax_group7.map(PALETTE).fillna("#666666"),
        alpha=0.4, linewidths=0, rasterized=True,
    )
    handles = []
    for group in DRAW_ORDER:
        n = int((plotted.tax_group7 == group).sum())
        if n == 0:
            continue
        handles.append(ax.scatter([], [], s=12, c=PALETTE[group], linewidths=0, label=f"{group} (n={n:,})"))
    x = plotted.esm_plddt.to_numpy(float)
    y = plotted.plddt_global.to_numpy(float)
    ax.plot([0, 100], [0, 100], color="#b0b0b0", lw=1.2, zorder=3)
    rho, _ = stats.spearmanr(x, y)
    r, _ = stats.pearsonr(x, y)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", width=3, length=6)
    ax.set_xlabel("ESMFold mean pLDDT (full precision)", fontsize=14)
    ax.set_ylabel("Global pLDDT (AlphaFold DB v6)", fontsize=14)
    ax.set_title(
        f"Full-precision Atlas means (n={len(plotted):,}): Spearman rho={rho:.3f}, Pearson r={r:.3f}",
        fontsize=11,
    )
    leg = ax.legend(handles=handles, fontsize=9, loc="lower right", frameon=False)
    for handle in leg.legend_handles:
        handle.set_alpha(1)
    fig.tight_layout()
    png = OUT / "plddt_af2_vs_esmfold_precise.png"
    pdf = OUT / "plddt_af2_vs_esmfold_precise.pdf"
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    print("wrote", png, flush=True)
    print("wrote", pdf, flush=True)
    print("PLOT_PRECISE_DONE", flush=True)


if __name__ == "__main__":
    main()
