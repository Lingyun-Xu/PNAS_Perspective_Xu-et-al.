#!/usr/bin/env python3
"""HDBSCAN-only clustering for the 3,800 selected plant sequences, K window widened to [0, 200].

Same recipe and scoring as hdbscan_sel3800_clean.py, whose best K (100) sat on the upper edge of
its [0, 100] window. Reuses that run's saved UMAP layouts, so figures are directly comparable,
and writes to dr/sel3800/hdbscan_clean_K0_200 (the K0_100 outputs are left untouched).
Adds hdbscan_score_vs_K.png.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
import plant_library_distances as pl

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
SEL = ROOT / "campaign" / "selection_set2"
PREV = ROOT / "campaign" / "dr" / "set2" / "hdbscan_clean"
OUT = ROOT / "campaign" / "dr" / "set2" / "hdbscan_clean_K0_200"
TAX = ROOT / "campaign" / "figures" / "genera_set2" / "selected_with_taxonomy.tsv"
AF_DIRS = [str(ROOT / name) for name in [
    "af_emb", "af_emb_p1", "af_emb_p2", "af_emb_p3",
    "af_long_p0", "af_long_p1", "af_long_p2", "af_long_p3",
]]

UMAP_NN = 30
UMAP_MIN_DIST = 0.45
K_LO, K_HI = 0, 200

NOISE_COLOR = "#B0B0B0"
CB_COLORS = [
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442",
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677",
    "#882255", "#AA4499", "#661100", "#6699CC", "#AA3377", "#5AAE61", "#FDB863",
    "#B2ABD2", "#E66101", "#5E3C99", "#1B7837", "#762A83", "#C51B7D", "#01665E",
    "#8C510A", "#35978F", "#BF812D", "#543005", "#80CDC1", "#DFC27D", "#018571",
    "#A6DBA0", "#C2A5CF", "#7B3294", "#008837", "#2C7BB6",
]


def try_umap(X, n_neighbors, min_dist, n_components=2):
    import umap
    return umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="euclidean",
        random_state=0,
        n_jobs=1,
    ).fit_transform(X).astype(np.float32)


def try_hdbscan(X, min_cluster_size, min_samples, epsilon, method="eom"):
    n_jobs = int(__import__("os").environ.get("NSLOTS", "8"))
    try:
        from sklearn.cluster import HDBSCAN as _HDBSCAN
        kwargs = dict(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            n_jobs=n_jobs,
            cluster_selection_method=method,
        )
        try:
            clusterer = _HDBSCAN(cluster_selection_epsilon=epsilon, **kwargs)
        except TypeError:
            clusterer = _HDBSCAN(**kwargs)
    except ImportError:
        import hdbscan
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=epsilon,
            cluster_selection_method=method,
            metric="euclidean",
            core_dist_n_jobs=n_jobs,
        )
    return clusterer.fit_predict(X)


def score_separation(X2, labels):
    """Prefer cleanly separated multi-cluster solutions; reject one giant blob."""
    n = len(labels)
    noise = int((labels < 0).sum())
    clusters = sorted({int(x) for x in labels if x >= 0})
    n_cl = len(clusters)
    sizes = [int((labels == c).sum()) for c in clusters]
    frac_noise = noise / max(n, 1)
    min_sz = min(sizes) if sizes else 0
    med_sz = float(np.median(sizes)) if sizes else 0.0
    mean_sz = float(np.mean(sizes)) if sizes else 0.0
    max_frac = (max(sizes) / sum(sizes)) if sizes else 1.0

    sil = -1.0
    mask = labels >= 0
    if n_cl >= 2 and int(mask.sum()) >= 50:
        try:
            sil = float(silhouette_score(
                X2[mask], labels[mask],
                sample_size=min(2500, int(mask.sum())),
            ))
        except Exception:
            sil = -1.0

    size_cv = float(np.std(sizes) / mean_sz) if mean_sz > 0 else 10.0

    score = (
        5.0 * sil
        - 4.0 * frac_noise
        - 12.0 * max(0.0, max_frac - 0.45)
        - (3.0 if min_sz < 8 else 0.0)
        - (1.5 if min_sz < 12 else 0.0)
        - 0.2 * min(size_cv, 4.0)
        - (15.0 if frac_noise > 0.35 else 0.0)
        - (25.0 if n_cl < 2 else 0.0)
        - (20.0 if sil < 0.05 else 0.0)
    )
    return {
        "score": float(score),
        "silhouette": sil,
        "n_clusters": n_cl,
        "n_noise": noise,
        "frac_noise": frac_noise,
        "min_size": min_sz,
        "median_size": med_sz,
        "mean_size": mean_sz,
        "max_frac": float(max_frac),
        "size_cv": size_cv,
        "sizes": sizes,
    }


def jsonable(meta):
    return {
        k: (float(v) if isinstance(v, (np.floating, float))
            else int(v) if isinstance(v, (np.integer, int)) else v)
        for k, v in meta.items() if k != "sizes"
    }


def plot_plain(path, x, y, title):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(x, y, s=6, c="#4C78A8", alpha=0.5, linewidths=0, rasterized=True)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_hdbscan(path, x, y, labels, title):
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    noise = labels < 0
    ax.scatter(x[noise], y[noise], s=5, c=NOISE_COLOR, alpha=0.35, linewidths=0,
               rasterized=True, label=f"noise (n={int(noise.sum())})", zorder=1)
    clusters = sorted({int(c) for c in labels if c >= 0})
    for i, c in enumerate(clusters):
        m = labels == c
        ax.scatter(x[m], y[m], s=7, color=CB_COLORS[i % len(CB_COLORS)],
                   alpha=0.7, linewidths=0, rasterized=True,
                   label=f"c{c} (n={int(m.sum())})", zorder=2)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if len(clusters) <= 20:
        ax.legend(frameon=False, fontsize=5.5, loc="best", markerscale=1.1,
                  ncol=2 if len(clusters) > 10 else 1)
    else:
        ax.text(0.02, 0.98, f"{len(clusters)} clusters + noise",
                transform=ax.transAxes, va="top", fontsize=9)
        ax.legend(frameon=False, fontsize=4.8, loc="center left",
                  bbox_to_anchor=(1.01, 0.5), markerscale=1.0, ncol=1)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_score_vs_k(path, per_k, chosen_k):
    """Best score, silhouette and noise at each K, with the chosen K marked."""
    if not per_k:
        return
    df = pd.DataFrame(per_k).sort_values("n_clusters")
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0), sharex=True)
    for ax, col, label in zip(
        axes,
        ("best_score", "silhouette", "frac_noise"),
        ("Best score", "Silhouette", "Noise fraction"),
    ):
        ax.plot(df.n_clusters, df[col], "-o", ms=3, lw=1, color="#4C78A8")
        ax.axvline(chosen_k, color="#D55E00", lw=1, ls="--")
        ax.axvline(100, color="#999999", lw=0.8, ls=":")
        ax.set_ylabel(label)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_title(f"HDBSCAN on UMAP (selection_3800, K window 0-200): chosen K={chosen_k}")
    axes[-1].set_xlabel("Number of clusters (K); dotted line = old window edge (100)")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def pick_reps(table, labels, X2):
    rows = []
    for c in sorted({int(x) for x in labels if x >= 0}):
        idx = np.where(labels == c)[0]
        xy = X2[idx]
        centroid = xy.mean(axis=0)
        d2 = ((xy - centroid) ** 2).sum(axis=1)
        i = int(np.argmin(d2))
        row = table.iloc[idx[i]]
        rows.append({
            "cluster": c,
            "n_members": int(len(idx)),
            "seq_id": row.seq_id,
            "representative_accession": row.representative_accession,
            "organism": row.get("organism", row.get("organism_scientific", "")),
            "genus": row.get("genus", ""),
            "umap1": float(xy[i, 0]),
            "umap2": float(xy[i, 1]),
            "dist_to_umap_centroid": float(np.sqrt(d2[i])),
        })
    return pd.DataFrame(rows)


def load_table_and_emb():
    if not (SEL / "SELECT_DONE").exists():
        raise SystemExit("selection_3800 SELECT_DONE missing")
    table = pd.read_csv(SEL / "selected_sequences.tsv", sep="\t")
    table = table.drop_duplicates("seq_id").copy()
    table["seq_id"] = table.seq_id.astype(str)
    table["representative_accession"] = table.representative_accession.astype(str)
    if TAX.exists():
        tax = pd.read_csv(TAX, sep="\t")
        tax["seq_id"] = tax.seq_id.astype(str)
        keep_cols = [c for c in ("seq_id", "organism", "genus", "species") if c in tax.columns]
        table = table.merge(tax[keep_cols], on="seq_id", how="left")
    if "organism" not in table.columns and "organism_scientific" in table.columns:
        table["organism"] = table.organism_scientific
    if "genus" not in table.columns:
        table["genus"] = (
            table["organism"].fillna("").astype(str).str.split().str[0]
            if "organism" in table.columns else ""
        )
    keep = set(table.seq_id)
    emb, index = pl.load_subset(AF_DIRS, keep)
    missing = [s for s in table.seq_id if s not in index]
    if missing:
        raise SystemExit(f"{len(missing)} seq_ids missing embeddings")
    emb = emb[[index[s] for s in table.seq_id]].astype(np.float32)
    return table.reset_index(drop=True), emb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table, emb = load_table_and_emb()
    print(f"sel3800 n={len(table)} emb={emb.shape}", flush=True)

    scaled = StandardScaler().fit_transform(emb)
    n_pca = min(50, emb.shape[0] - 1, emb.shape[1])
    pca = PCA(n_components=n_pca, random_state=0).fit_transform(scaled)

    print(
        f"fitting open UMAP n_neighbors={UMAP_NN} min_dist={UMAP_MIN_DIST}",
        flush=True,
    )
    p2 = PREV / f"umap2_nn{UMAP_NN}_md{UMAP_MIN_DIST:.2f}.npy"
    p5 = PREV / f"umap5_nn{UMAP_NN}_md{UMAP_MIN_DIST:.2f}.npy"
    if p2.exists() and p5.exists():
        # identical layout to the K0_100 run, so the two figures can be compared point for point
        X2, X5 = np.load(p2), np.load(p5)
        print(f"reusing UMAP layouts from {PREV}", flush=True)
    else:
        X2 = try_umap(pca, UMAP_NN, UMAP_MIN_DIST, n_components=2)
        X5 = try_umap(pca, UMAP_NN, UMAP_MIN_DIST, n_components=5)
    np.save(OUT / f"umap2_nn{UMAP_NN}_md{UMAP_MIN_DIST:.2f}.npy", X2)
    np.save(OUT / f"umap5_nn{UMAP_NN}_md{UMAP_MIN_DIST:.2f}.npy", X5)

    layout_name = f"umap_layout_nn{UMAP_NN}_md{UMAP_MIN_DIST:.2f}"
    plot_plain(
        OUT / f"{layout_name}.png", X2[:, 0], X2[:, 1],
        f"UMAP layout only (no clustering)\n"
        f"n_neighbors={UMAP_NN}, min_dist={UMAP_MIN_DIST}, "
        f"PCA→{n_pca}d then UMAP, selection_3800 n={len(table):,}",
    )
    layout_tsv = table.copy()
    layout_tsv["umap1"] = X2[:, 0]
    layout_tsv["umap2"] = X2[:, 1]
    layout_tsv.to_csv(OUT / f"{layout_name}.tsv", sep="\t", index=False)

    spaces = [
        (f"umap2_nn{UMAP_NN}_md{UMAP_MIN_DIST:.2f}", X2),
        (f"umap5_nn{UMAP_NN}_md{UMAP_MIN_DIST:.2f}", X5),
    ]

    grid = []
    for space_name, X in spaces:
        for method in ("eom", "leaf"):
            for mcs in range(5, 26):
                for ms in (3, 5, 8, 10, 12, 15, None):
                    min_samples = ms if ms is not None else mcs
                    if min_samples > mcs:
                        continue
                    for eps in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
                        labels = try_hdbscan(X, mcs, min_samples, eps, method=method)
                        meta = score_separation(X2, labels)
                        meta.update({
                            "space": space_name,
                            "cluster_selection_method": method,
                            "min_cluster_size": mcs,
                            "min_samples": min_samples,
                            "epsilon": eps,
                            "umap_n_neighbors": UMAP_NN,
                            "umap_min_dist": UMAP_MIN_DIST,
                        })
                        grid.append((meta["score"], meta, labels))
                        in_win = K_LO <= meta["n_clusters"] <= K_HI
                        ok_sep = meta["max_frac"] <= 0.55 and meta["silhouette"] >= 0.1
                        mark = ""
                        if in_win and ok_sep:
                            mark = " *"
                        elif in_win:
                            mark = " ."
                        print(
                            f"try {space_name} {method} mcs={mcs} ms={min_samples} "
                            f"eps={eps} -> K={meta['n_clusters']} "
                            f"noise={meta['frac_noise']:.2f} "
                            f"max_frac={meta['max_frac']:.2f} "
                            f"sil={meta['silhouette']:.3f} "
                            f"score={meta['score']:.3f}{mark}",
                            flush=True,
                        )

    eligible = [
        g for g in grid
        if K_LO <= g[1]["n_clusters"] <= K_HI
        and g[1]["max_frac"] <= 0.55
        and g[1]["frac_noise"] <= 0.40
        and g[1]["n_clusters"] >= 2
        and g[1]["silhouette"] >= 0.08
    ]
    if not eligible:
        eligible = [
            g for g in grid
            if K_LO <= g[1]["n_clusters"] <= K_HI
            and g[1]["n_clusters"] >= 5
            and g[1]["frac_noise"] <= 0.45
        ]
    if not eligible:
        eligible = [g for g in grid if K_LO <= g[1]["n_clusters"] <= K_HI]

    eligible.sort(key=lambda t: t[0], reverse=True)
    best_score, best_meta, best_labels = eligible[0]
    print("BEST", json.dumps(jsonable(best_meta)), flush=True)

    scores = np.array([g[0] for g in eligible])
    q75 = float(np.quantile(scores, 0.75)) if len(scores) else best_score
    top = [g for g in eligible if g[0] >= q75] or eligible
    alt = sorted(top, key=lambda t: (t[1]["frac_noise"], -t[1]["silhouette"], t[1]["max_frac"]))[0]

    k_counts = Counter(g[1]["n_clusters"] for g in eligible)
    k_best = {}
    for sc, meta, _ in eligible:
        k = meta["n_clusters"]
        if k not in k_best or sc > k_best[k][0]:
            k_best[k] = (sc, meta)

    for tag, meta, labels in (("best", best_meta, best_labels), ("alt", alt[1], alt[2])):
        k = meta["n_clusters"]
        stem = (
            f"hdbscan_on_{meta['space']}_K{k}_{tag}"
            f"_mcs{meta['min_cluster_size']}_ms{meta['min_samples']}"
            f"_eps{meta['epsilon']}_{meta['cluster_selection_method']}"
        )
        out = table.copy()
        out["cluster"] = labels
        out["umap1"] = X2[:, 0]
        out["umap2"] = X2[:, 1]
        out.to_csv(OUT / f"{stem}_clusters.tsv", sep="\t", index=False)
        (OUT / f"{stem}_params.json").write_text(json.dumps(jsonable(meta), indent=2) + "\n")
        title = (
            f"HDBSCAN on {meta['space']} | method={meta['cluster_selection_method']}\n"
            f"mcs={meta['min_cluster_size']}, ms={meta['min_samples']}, "
            f"eps={meta['epsilon']} → K={k}, "
            f"noise={meta['frac_noise']:.0%}, max_frac={meta['max_frac']:.0%}, "
            f"sil={meta['silhouette']:.2f} (selection_3800 n={len(table):,})"
        )
        plot_hdbscan(OUT / f"{stem}.png", X2[:, 0], X2[:, 1], labels, title)
        plot_hdbscan(OUT / f"hdbscan_{tag}_K{k}.png", X2[:, 0], X2[:, 1], labels, title)
        pick_reps(out, labels, X2).to_csv(OUT / f"{stem}_representatives.tsv", sep="\t", index=False)
        print(f"WROTE {stem}", flush=True)

    rows = []
    seen = set()
    for sc, meta, _ in eligible:
        key = (
            meta["space"], meta["cluster_selection_method"],
            meta["min_cluster_size"], meta["min_samples"],
            meta["epsilon"], meta["n_clusters"],
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append({"rank_score": sc, **jsonable(meta)})
    pd.DataFrame(rows).to_csv(OUT / f"hdbscan_grid_K{K_LO}_{K_HI}.tsv", sep="\t", index=False)

    per_k = []
    for k in sorted(k_best):
        sc, meta = k_best[k]
        per_k.append({"n_clusters": k, "best_score": sc, "n_param_sets": k_counts[k],
                      **jsonable(meta)})
    pd.DataFrame(per_k).to_csv(OUT / "hdbscan_best_score_per_K.tsv", sep="\t", index=False)
    plot_score_vs_k(OUT / "hdbscan_score_vs_K.png", per_k, int(best_meta["n_clusters"]))

    summary = {
        "n_sequences": int(len(table)),
        "selection": "selection_set2",
        "method": "HDBSCAN",
        "layout": f"UMAP n_neighbors={UMAP_NN} min_dist={UMAP_MIN_DIST} on PCA{n_pca}",
        "K_window": [K_LO, K_HI],
        "objective": "clean_separation_silhouette_low_noise_no_giant_cluster",
        "n_grid_total": len(grid),
        "n_eligible": len(eligible),
        "chosen_K": int(best_meta["n_clusters"]),
        "best": jsonable(best_meta),
        "alt": jsonable(alt[1]),
        "figure_naming": (
            "umap_layout_nn{NN}_md{MD}.png = UMAP only; "
            "hdbscan_on_{space}_K{K}_{best|alt}_mcs*_ms*_eps*_{eom|leaf}.png = HDBSCAN"
        ),
    }
    (OUT / "hdbscan_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "README.txt").write_text(
        "selection_3800 HDBSCAN-only outputs (same recipe as pdb3825 hdbscan_clean)\n"
        "=========================================================================\n"
        f"UMAP layout (no clusters): {layout_name}.png\n"
        f"  params: n_neighbors={UMAP_NN}, min_dist={UMAP_MIN_DIST}\n"
        "HDBSCAN figures: hdbscan_on_<space>_K<k>_<best|alt>_mcs*_ms*_eps*_<eom|leaf>.png\n"
        "  Short aliases: hdbscan_best_K<k>.png , hdbscan_alt_K<k>.png\n"
        "Tables: hdbscan_grid_K0_200.tsv , hdbscan_best_score_per_K.tsv , hdbscan_summary.json\n"
        "Score curve: hdbscan_score_vs_K.png (K window widened from 0-100 to 0-200)\n"
    )
    (OUT / "HDBSCAN_SEL3800_K200_DONE").write_text("ok\n")
    print("CHOSEN_K", best_meta["n_clusters"], flush=True)
    print("HDBSCAN_SEL3800_K200_DONE", flush=True)


if __name__ == "__main__":
    main()
