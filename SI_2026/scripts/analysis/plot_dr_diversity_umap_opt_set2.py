#!/usr/bin/env python3
"""Optimized joint UMAP diversity panels for sel3800 vs pdb3825.

Uses the *shared clean recipe* from hdbscan_*_clean:
  UMAP: n_neighbors=30, min_dist=0.45 on PCA50
  HDBSCAN (pdb3825 winner, applied identically): mcs=14, ms=3, eps=0.05, eom

Keeps the NN1-colored joint plot (high-d packing) but with a clearer shared
color scale, and adds matching HDBSCAN panels on the same UMAP axes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
sys.path.insert(0, str(ROOT))
import plant_library_distances as pl

SEL = ROOT / "campaign" / "selection_set2"
PDB_SEQ = ROOT / "campaign" / "dr" / "pdb3825" / "pdb3825_sequences.tsv"
OUT = ROOT / "campaign" / "figures" / "dr_diversity_set2_vs_pdb3825"

AF_DIRS = [str(ROOT / name) for name in [
    "af_emb", "af_emb_p1", "af_emb_p2", "af_emb_p3",
    "af_long_p0", "af_long_p1", "af_long_p2", "af_long_p3",
]]
PDB_DIRS = [str(ROOT / name) for name in [
    "pdb_short_p0", "pdb_short_p1", "pdb_short_p2",
    "pdb_rec_s0", "pdb_rec_s1", "pdb_rec_s2", "pdb_rec_s3",
    "pdb_long_v6", "pdb_rec_long", "pdb_rec_long0", "pdb_rec_long1",
]]

NAVY = "#001f3f"
ORANGE = "#E07A2F"
NOISE = "#B0B0B0"
# Shared clean / optimized params (pdb3825 HDBSCAN winner + shared UMAP)
UMAP_NN = 30
UMAP_MIN_DIST = 0.45
HDB_MCS = 14
HDB_MS = 3
HDB_EPS = 0.05
HDB_METHOD = "eom"

CB_COLORS = [
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442",
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677",
    "#882255", "#AA4499", "#661100", "#6699CC", "#AA3377", "#5AAE61", "#FDB863",
    "#B2ABD2", "#E66101", "#5E3C99", "#1B7837", "#762A83", "#C51B7D", "#01665E",
]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def load_sel3800():
    table = pd.read_csv(SEL / "selected_sequences.tsv", sep="\t")
    table = table.drop_duplicates("seq_id").copy()
    table["seq_id"] = table.seq_id.astype(str)
    emb, index = pl.load_subset(AF_DIRS, set(table.seq_id))
    emb = emb[[index[s] for s in table.seq_id]].astype(np.float32)
    return table.reset_index(drop=True), emb


def load_pdb3825():
    table = pd.read_csv(PDB_SEQ, sep="\t")
    table["embed_id"] = table.embed_id.astype(str)
    emb, index = pl.load_subset(PDB_DIRS, set(table.embed_id))
    emb = emb[[index[e] for e in table.embed_id]].astype(np.float32)
    return table.reset_index(drop=True), emb


def try_umap(X):
    import umap
    return umap.UMAP(
        n_components=2,
        n_neighbors=UMAP_NN,
        min_dist=UMAP_MIN_DIST,
        metric="euclidean",
        random_state=0,
        n_jobs=1,
    ).fit_transform(X).astype(np.float32)


def try_hdbscan(X):
    n_jobs = int(__import__("os").environ.get("NSLOTS", "4"))
    try:
        from sklearn.cluster import HDBSCAN as _HDBSCAN
        kwargs = dict(
            min_cluster_size=HDB_MCS,
            min_samples=HDB_MS,
            metric="euclidean",
            n_jobs=n_jobs,
            cluster_selection_method=HDB_METHOD,
        )
        try:
            clusterer = _HDBSCAN(cluster_selection_epsilon=HDB_EPS, **kwargs)
        except TypeError:
            clusterer = _HDBSCAN(**kwargs)
    except ImportError:
        import hdbscan
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=HDB_MCS,
            min_samples=HDB_MS,
            cluster_selection_epsilon=HDB_EPS,
            cluster_selection_method=HDB_METHOD,
            metric="euclidean",
            core_dist_n_jobs=n_jobs,
        )
    return np.asarray(clusterer.fit_predict(X), dtype=int)


def nn1(X):
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean")
    nn.fit(X)
    d, _ = nn.kneighbors(X)
    return d[:, 1].astype(np.float64)


def cluster_stats(labels):
    lab = np.asarray(labels)
    noise = int((lab < 0).sum())
    clusters = sorted({int(c) for c in lab if c >= 0})
    sizes = [int((lab == c).sum()) for c in clusters]
    return {
        "n": int(len(lab)),
        "n_clusters": len(clusters),
        "n_noise": noise,
        "frac_noise": float(noise / len(lab)) if len(lab) else 0.0,
        "median_size": float(np.median(sizes)) if sizes else 0.0,
        "max_frac": float(max(sizes) / sum(sizes)) if sizes else 0.0,
    }


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=240, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_hdbscan_panel(ax, xy, labels, title):
    lab = np.asarray(labels)
    noise = lab < 0
    ax.scatter(xy[noise, 0], xy[noise, 1], s=5, c=NOISE, alpha=0.35,
               linewidths=0, rasterized=True, zorder=1)
    clusters = sorted({int(c) for c in lab if c >= 0})
    for i, c in enumerate(clusters):
        m = lab == c
        ax.scatter(xy[m, 0], xy[m, 1], s=7, color=CB_COLORS[i % len(CB_COLORS)],
                   alpha=0.75, linewidths=0, rasterized=True, zorder=2)
    st = cluster_stats(lab)
    ax.set_title(
        f"{title}\nK={st['n_clusters']}, noise={st['frac_noise']:.0%}, "
        f"max_frac={st['max_frac']:.0%}",
        fontsize=10,
    )
    style(ax)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("loading embeddings", flush=True)
    t3800, e3800 = load_sel3800()
    tpdb, epdb = load_pdb3825()

    cohort = np.array(["sel3800"] * len(e3800) + ["pdb3825"] * len(epdb))
    X = np.vstack([e3800, epdb])
    Xs = StandardScaler().fit_transform(X)
    n_pca = min(50, Xs.shape[0] - 1, Xs.shape[1])
    Xp = PCA(n_components=n_pca, random_state=0).fit_transform(Xs)
    print(f"joint PCA{n_pca}; shared UMAP nn={UMAP_NN} md={UMAP_MIN_DIST}", flush=True)
    X_umap = try_umap(Xp)

    d_nn = nn1(Xs)  # high-d NN in joint z-scored space
    m3800 = cohort == "sel3800"
    mpdb = cohort == "pdb3825"

    print(
        f"shared HDBSCAN mcs={HDB_MCS} ms={HDB_MS} eps={HDB_EPS} {HDB_METHOD}",
        flush=True,
    )
    # Fit once on all joint UMAP points (same space + same params)
    lab_joint = try_hdbscan(X_umap)
    # Cohort-only on shared UMAP 2D (can collapse dense UMAP clouds)
    lab_pdb_umap = try_hdbscan(X_umap[mpdb])
    lab_3800_umap = try_hdbscan(X_umap[m3800])
    # Fairer: same HDBSCAN params in joint PCA50 (higher-d), plot on UMAP
    print("HDBSCAN on joint PCA50 per cohort", flush=True)
    lab_pdb = try_hdbscan(Xp[mpdb])
    lab_3800 = try_hdbscan(Xp[m3800])

    stats = {
        "umap": {"n_neighbors": UMAP_NN, "min_dist": UMAP_MIN_DIST, "pca": n_pca},
        "hdbscan_shared": {
            "min_cluster_size": HDB_MCS,
            "min_samples": HDB_MS,
            "epsilon": HDB_EPS,
            "method": HDB_METHOD,
            "source": "pdb3825_clean_best",
        },
        "nn1_median": {
            "pdb3825": float(np.median(d_nn[mpdb])),
            "sel3800": float(np.median(d_nn[m3800])),
        },
        "hdbscan_on_joint_umap_all": cluster_stats(lab_joint),
        "hdbscan_on_joint_umap_pdb_only": cluster_stats(lab_pdb_umap),
        "hdbscan_on_joint_umap_3800_only": cluster_stats(lab_3800_umap),
        "hdbscan_on_joint_pca50_pdb_only": cluster_stats(lab_pdb),
        "hdbscan_on_joint_pca50_3800_only": cluster_stats(lab_3800),
    }
    (OUT / "joint_shared_params_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)

    # coords export
    out_rows = []
    for i in range(len(cohort)):
        row = {
            "cohort": cohort[i],
            "umap1": float(X_umap[i, 0]),
            "umap2": float(X_umap[i, 1]),
            "nn1_joint_z": float(d_nn[i]),
            "hdbscan_joint_all": int(lab_joint[i]),
        }
        if cohort[i] == "sel3800":
            row["seq_id"] = t3800.iloc[i]["seq_id"]
            row["hdbscan_umap"] = int(lab_3800_umap[i])
            row["hdbscan_pca50"] = int(lab_3800[i])
        else:
            j = i - len(e3800)
            row["embed_id"] = tpdb.iloc[j]["embed_id"]
            row["hdbscan_umap"] = int(lab_pdb_umap[j])
            row["hdbscan_pca50"] = int(lab_pdb[j])
        out_rows.append(row)
    pd.DataFrame(out_rows).to_csv(OUT / "joint_umap_shared_params_coords.tsv", sep="\t", index=False)

    lim_x = (float(X_umap[:, 0].min()) - 0.4, float(X_umap[:, 0].max()) + 0.4)
    lim_y = (float(X_umap[:, 1].min()) - 0.4, float(X_umap[:, 1].max()) + 0.4)
    # PowerNorm softens the huge NN gap so both panels use the scale
    vmin = float(np.quantile(d_nn, 0.02))
    vmax = float(np.quantile(d_nn, 0.98))
    norm = PowerNorm(gamma=0.55, vmin=vmin, vmax=vmax)

    # ========== optimized NN1 figure (replace/upgrade joint_umap_colored_by_nn1) ==========
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), sharex=True, sharey=True)
    for ax, mask, name, edge in (
        (axes[0], mpdb, "PDB plant 3825", NAVY),
        (axes[1], m3800, "selection_set2", ORANGE),
    ):
        # faint underlay of the other cohort for shared-axis context
        other = ~mask
        ax.scatter(X_umap[other, 0], X_umap[other, 1], s=3, c="#DDDDDD", alpha=0.25,
                   linewidths=0, rasterized=True, zorder=0)
        sc = ax.scatter(
            X_umap[mask, 0], X_umap[mask, 1], c=d_nn[mask], s=10,
            cmap="magma", norm=norm, alpha=0.85, linewidths=0,
            rasterized=True, zorder=2,
        )
        med = float(np.median(d_nn[mask]))
        ax.set_xlim(*lim_x)
        ax.set_ylim(*lim_y)
        ax.set_xlabel("Joint UMAP 1")
        ax.set_ylabel("Joint UMAP 2")
        ax.set_title(f"{name}\nmedian NN1 = {med:.1f}", fontsize=11, color=edge)
        ax.text(
            0.02, 0.98,
            f"n={int(mask.sum()):,}",
            transform=ax.transAxes, va="top", fontsize=9, color="#444444",
        )
        style(ax)
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
    cbar.set_label("Nearest-neighbor distance\n(joint z-scored ESM emb.)", fontsize=9)
    fig.suptitle(
        f"Shared UMAP (nn={UMAP_NN}, min_dist={UMAP_MIN_DIST})  ·  "
        "color = high-d packing  ·  dark=packed, bright=isolated",
        y=1.02, fontsize=12,
    )
    fig.tight_layout()
    save(fig, "joint_umap_colored_by_nn1")

    # ========== HDBSCAN on PCA50 (shared params), shown on joint UMAP ==========
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), sharex=True, sharey=True)
    for ax, xy, lab, name in (
        (axes[0], X_umap[mpdb], lab_pdb, "PDB plant 3825"),
        (axes[1], X_umap[m3800], lab_3800, "selection_set2"),
    ):
        plot_hdbscan_panel(ax, xy, lab, name)
        ax.set_xlim(*lim_x)
        ax.set_ylim(*lim_y)
        ax.set_xlabel("Joint UMAP 1")
        ax.set_ylabel("Joint UMAP 2")
    fig.suptitle(
        f"HDBSCAN in joint PCA{n_pca} (not 2D UMAP) with shared params "
        f"mcs={HDB_MCS}/ms={HDB_MS}/eps={HDB_EPS}/{HDB_METHOD}; "
        "colors plotted on joint UMAP",
        y=1.02, fontsize=11,
    )
    fig.tight_layout()
    save(fig, "joint_umap_hdbscan_shared_params")

    # UMAP-space HDBSCAN (for contrast / known 2D collapse)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), sharex=True, sharey=True)
    for ax, xy, lab, name in (
        (axes[0], X_umap[mpdb], lab_pdb_umap, "PDB · HDBSCAN on UMAP2"),
        (axes[1], X_umap[m3800], lab_3800_umap, "3800 · HDBSCAN on UMAP2"),
    ):
        plot_hdbscan_panel(ax, xy, lab, name)
        ax.set_xlim(*lim_x); ax.set_ylim(*lim_y)
        ax.set_xlabel("Joint UMAP 1"); ax.set_ylabel("Joint UMAP 2")
    fig.suptitle(
        "Same HDBSCAN params on 2D UMAP only (can merge high-d-diverse points)",
        y=1.02, fontsize=11,
    )
    fig.tight_layout()
    save(fig, "joint_umap_hdbscan_on_umap2_contrast")

    # ========== 2×2 panel: NN1 + PCA50 HDBSCAN ==========
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 11.0), sharex=True, sharey=True)
    for ax, mask, name in (
        (axes[0, 0], mpdb, "PDB3825 · NN1"),
        (axes[0, 1], m3800, "3800 · NN1"),
    ):
        sc = ax.scatter(
            X_umap[mask, 0], X_umap[mask, 1], c=d_nn[mask], s=8,
            cmap="magma", norm=norm, alpha=0.85, linewidths=0, rasterized=True,
        )
        ax.set_title(f"{name} (med={np.median(d_nn[mask]):.1f})")
        ax.set_xlim(*lim_x); ax.set_ylim(*lim_y)
        style(ax)
    plot_hdbscan_panel(axes[1, 0], X_umap[mpdb], lab_pdb, "PDB3825 · HDBSCAN on PCA50")
    plot_hdbscan_panel(axes[1, 1], X_umap[m3800], lab_3800, "3800 · HDBSCAN on PCA50")
    for ax in axes[1, :]:
        ax.set_xlim(*lim_x); ax.set_ylim(*lim_y)
        ax.set_xlabel("Joint UMAP 1")
    for ax in axes[:, 0]:
        ax.set_ylabel("Joint UMAP 2")
    fig.colorbar(sc, ax=axes[0, :], fraction=0.03, pad=0.02, label="NN1")
    fig.suptitle(
        f"Joint view · UMAP nn={UMAP_NN}/md={UMAP_MIN_DIST} · "
        f"HDBSCAN(PCA50) mcs={HDB_MCS}/ms={HDB_MS}/eps={HDB_EPS}/{HDB_METHOD}",
        y=1.01, fontsize=12,
    )
    fig.tight_layout()
    save(fig, "joint_umap_nn1_hdbscan_panel")

    # ========== overlay: both cohorts, NN1 for 3800 on top of grey PDB ==========
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    sc1 = ax.scatter(
        X_umap[mpdb, 0], X_umap[mpdb, 1], c=d_nn[mpdb], s=8,
        cmap="magma", norm=norm, alpha=0.55, linewidths=0, rasterized=True,
        label="PDB3825",
    )
    ax.scatter(
        X_umap[m3800, 0], X_umap[m3800, 1], c=d_nn[m3800], s=11,
        cmap="magma", norm=norm, alpha=0.90, linewidths=0.15,
        edgecolors="white", rasterized=True, label="selection_set2",
    )
    ax.set_xlabel("Joint UMAP 1")
    ax.set_ylabel("Joint UMAP 2")
    ax.set_title(
        f"Overlay on shared UMAP\n"
        f"PDB med NN1={np.median(d_nn[mpdb]):.1f}  ·  "
        f"3800 med NN1={np.median(d_nn[m3800]):.1f}"
    )
    cbar = fig.colorbar(sc1, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("NN1 (joint z-scored emb.)")
    style(ax)
    fig.tight_layout()
    save(fig, "joint_umap_nn1_overlay")

    (OUT / "DIVERSITY_UMAP_OPT_DONE").write_text("ok\n")
    print("DIVERSITY_UMAP_OPT_DONE", flush=True)


if __name__ == "__main__":
    main()
