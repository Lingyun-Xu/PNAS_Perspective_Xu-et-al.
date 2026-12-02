#!/usr/bin/env python3
"""Compare high-dimensional embedding diversity: selection_3800 vs PDB plant 3825.

Diversity is measured in the native ESM embedding space (and PCA of it),
not in the 2D UMAP used for HDBSCAN plots. Metrics:

  - RMS radius / mean distance to centroid (spread)
  - nearest-neighbor distance distribution (local sparsity)
  - sampled pairwise Euclidean distances (global spread)
  - PCA cumulative variance + participation ratio (effective dimensionality)
  - joint PCA of both sets (same axes) for fair side-by-side spread
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
GRAY = "#888888"
RNG = np.random.default_rng(0)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)


def load_sel3800():
    table = pd.read_csv(SEL / "selected_sequences.tsv", sep="\t")
    table = table.drop_duplicates("seq_id").copy()
    table["seq_id"] = table.seq_id.astype(str)
    keep = set(table.seq_id)
    emb, index = pl.load_subset(AF_DIRS, keep)
    missing = [s for s in table.seq_id if s not in index]
    if missing:
        raise SystemExit(f"sel3800 missing embeddings: {len(missing)}")
    emb = emb[[index[s] for s in table.seq_id]].astype(np.float32)
    return table.reset_index(drop=True), emb


def load_pdb3825():
    table = pd.read_csv(PDB_SEQ, sep="\t")
    table["embed_id"] = table.embed_id.astype(str)
    keep = set(table.embed_id)
    emb, index = pl.load_subset(PDB_DIRS, keep)
    missing = [e for e in table.embed_id if e not in index]
    if missing:
        raise SystemExit(f"pdb3825 missing embeddings: {len(missing)}")
    emb = emb[[index[e] for e in table.embed_id]].astype(np.float32)
    return table.reset_index(drop=True), emb


def participation_ratio(eigvals: np.ndarray) -> float:
    e = np.asarray(eigvals, float)
    e = e[e > 0]
    if not len(e):
        return 0.0
    return float((e.sum() ** 2) / (e ** 2).sum())


def sample_pairwise(X: np.ndarray, n_pairs: int = 80_000) -> np.ndarray:
    n = len(X)
    if n < 3:
        return np.array([], dtype=float)
    max_pairs = n * (n - 1) // 2
    n_pairs = min(n_pairs, max_pairs)
    i = RNG.integers(0, n, size=n_pairs * 2)
    j = RNG.integers(0, n, size=n_pairs * 2)
    m = i != j
    i, j = i[m][:n_pairs], j[m][:n_pairs]
    d = np.linalg.norm(X[i] - X[j], axis=1)
    return d.astype(np.float64)


def nn_distances(X: np.ndarray, k: int = 1) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto", metric="euclidean")
    nn.fit(X)
    dist, _ = nn.kneighbors(X)
    return dist[:, k].astype(np.float64)


def set_metrics(name: str, X_raw: np.ndarray, n_pca: int = 50) -> dict:
    """Metrics on within-set standardized embeddings."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_raw)
    centroid = Xs.mean(axis=0)
    to_c = np.linalg.norm(Xs - centroid, axis=1)
    pca = PCA(n_components=min(n_pca, Xs.shape[0] - 1, Xs.shape[1]), random_state=0)
    Xp = pca.fit_transform(Xs)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    pr = participation_ratio(pca.explained_variance_)
    pw = sample_pairwise(Xs)
    nn1 = nn_distances(Xs, k=1)
    nn5 = nn_distances(Xs, k=5)

    def n_for(frac):
        hit = np.where(cum >= frac)[0]
        return int(hit[0] + 1) if len(hit) else int(len(cum))

    return {
        "name": name,
        "n": int(len(Xs)),
        "dim": int(Xs.shape[1]),
        "rms_radius": float(np.sqrt(np.mean(to_c ** 2))),
        "median_dist_to_centroid": float(np.median(to_c)),
        "mean_dist_to_centroid": float(np.mean(to_c)),
        "median_nn1": float(np.median(nn1)),
        "mean_nn1": float(np.mean(nn1)),
        "median_nn5": float(np.median(nn5)),
        "median_pairwise": float(np.median(pw)),
        "mean_pairwise": float(np.mean(pw)),
        "p90_pairwise": float(np.quantile(pw, 0.90)),
        "participation_ratio_pca50": float(pr),
        "pcs_for_50pct_var": n_for(0.50),
        "pcs_for_80pct_var": n_for(0.80),
        "pcs_for_90pct_var": n_for(0.90),
        "var_pc1": float(evr[0]),
        "var_pc1_5": float(evr[:5].sum()),
        "cum_var": cum.tolist(),
        "pairwise_sample": pw,
        "nn1": nn1,
        "Xp2": Xp[:, :2],
        "Xs": Xs,
    }


def joint_metrics(Xa: np.ndarray, Xb: np.ndarray, names=("sel3800", "pdb3825")):
    """Standardize + PCA on the pooled set; report each cohort's spread in joint axes."""
    X = np.vstack([Xa, Xb])
    labels = np.array([names[0]] * len(Xa) + [names[1]] * len(Xb))
    Xs = StandardScaler().fit_transform(X)
    n_pca = min(50, Xs.shape[0] - 1, Xs.shape[1])
    pca = PCA(n_components=n_pca, random_state=0)
    Xp = pca.fit_transform(Xs)
    out = {"labels": labels, "Xp": Xp, "evr": pca.explained_variance_ratio_}
    for name in names:
        m = labels == name
        Y = Xs[m]
        c = Y.mean(axis=0)
        to_c = np.linalg.norm(Y - c, axis=1)
        pw = sample_pairwise(Y)
        nn1 = nn_distances(Y, k=1)
        out[name] = {
            "rms_radius_joint": float(np.sqrt(np.mean(to_c ** 2))),
            "median_dist_to_centroid_joint": float(np.median(to_c)),
            "median_pairwise_joint": float(np.median(pw)),
            "mean_pairwise_joint": float(np.mean(pw)),
            "median_nn1_joint": float(np.median(nn1)),
            "pairwise_sample": pw,
            "nn1": nn1,
        }
    # cross-set distances (how far are the two clouds)
    ia = RNG.choice(len(Xa), size=min(40_000, len(Xa)), replace=False)
    ib = RNG.choice(len(Xb), size=min(40_000, len(Xb)), replace=False)
    # pair randomly
    n = min(len(ia), len(ib))
    cross = np.linalg.norm(Xs[ia[:n]] - Xs[len(Xa) + ib[:n]], axis=1)
    out["cross_median"] = float(np.median(cross))
    out["cross_mean"] = float(np.mean(cross))
    return out


def kde_line(ax, values, color, label, x_grid):
    from scipy.stats import gaussian_kde
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 30:
        return
    hi = np.quantile(v, 0.995)
    v = v[v <= hi]
    kde = gaussian_kde(v)
    kde.set_bandwidth(kde.factor * 0.75)
    y = kde(x_grid)
    ax.plot(x_grid, y, color=color, lw=2.2, label=label)
    ax.fill_between(x_grid, y, color=color, alpha=0.12)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("loading sel3800", flush=True)
    t3800, e3800 = load_sel3800()
    print("loading pdb3825", flush=True)
    tpdb, epdb = load_pdb3825()
    print(f"shapes sel3800={e3800.shape} pdb3825={epdb.shape}", flush=True)

    if e3800.shape[1] != epdb.shape[1]:
        raise SystemExit(
            f"embedding dims differ: sel3800 {e3800.shape[1]} vs pdb {epdb.shape[1]}"
        )

    m3800 = set_metrics("sel3800", e3800)
    mpdb = set_metrics("pdb3825", epdb)
    print("within-set metrics done", flush=True)
    joint = joint_metrics(e3800, epdb)
    print("joint metrics done", flush=True)

    # ---- summary table ----
    rows = []
    for m in (m3800, mpdb):
        rows.append({k: v for k, v in m.items()
                     if k not in ("cum_var", "pairwise_sample", "nn1", "Xp2", "Xs")})
    summary = pd.DataFrame(rows)
    # add joint columns
    for name in ("sel3800", "pdb3825"):
        for k, v in joint[name].items():
            if k in ("pairwise_sample", "nn1"):
                continue
            summary.loc[summary.name == name, k] = v
    summary["cross_median_to_other"] = joint["cross_median"]
    summary["cross_mean_to_other"] = joint["cross_mean"]
    summary.to_csv(OUT / "diversity_summary.tsv", sep="\t", index=False)

    # verdict helpers: higher = more diverse for these
    higher_better = [
        "rms_radius", "median_dist_to_centroid", "median_nn1", "median_nn5",
        "median_pairwise", "p90_pairwise", "participation_ratio_pca50",
        "pcs_for_50pct_var", "pcs_for_80pct_var", "pcs_for_90pct_var",
        "rms_radius_joint", "median_pairwise_joint", "median_nn1_joint",
    ]
    # lower var_pc1 = less dominated by one axis = often more diverse
    lower_better = ["var_pc1", "var_pc1_5"]

    wins = {"sel3800": 0, "pdb3825": 0}
    verdict_lines = []
    for col in higher_better:
        a = float(summary.loc[summary.name == "sel3800", col].iloc[0])
        b = float(summary.loc[summary.name == "pdb3825", col].iloc[0])
        winner = "sel3800" if a > b else "pdb3825" if b > a else "tie"
        if winner in wins:
            wins[winner] += 1
        verdict_lines.append(f"{col}\t{a:.6g}\t{b:.6g}\t{winner}")
    for col in lower_better:
        a = float(summary.loc[summary.name == "sel3800", col].iloc[0])
        b = float(summary.loc[summary.name == "pdb3825", col].iloc[0])
        winner = "sel3800" if a < b else "pdb3825" if b < a else "tie"
        if winner in wins:
            wins[winner] += 1
        verdict_lines.append(f"{col}\t{a:.6g}\t{b:.6g}\t{winner}")

    (OUT / "metric_winners.tsv").write_text(
        "metric\tsel3800\tpdb3825\twinner\n" + "\n".join(verdict_lines) + "\n"
    )

    overall = (
        "sel3800" if wins["sel3800"] > wins["pdb3825"]
        else "pdb3825" if wins["pdb3825"] > wins["sel3800"]
        else "tie"
    )
    report = {
        "embedding_dim": int(e3800.shape[1]),
        "n_sel3800": int(len(e3800)),
        "n_pdb3825": int(len(epdb)),
        "metric_wins": wins,
        "overall_more_diverse": overall,
        "note": (
            "Higher spread / NN / pairwise / participation-ratio / PCs-to-X%var "
            "and lower PC1 concentration indicate more high-dimensional diversity. "
            "Within-set metrics use each set's own StandardScaler; joint_* use a "
            "pooled scaler+PCA so both sit on the same axes."
        ),
        "sel3800": {k: rows[0][k] for k in rows[0]},
        "pdb3825": {k: rows[1][k] for k in rows[1]},
        "joint": {
            "sel3800": {k: v for k, v in joint["sel3800"].items()
                        if k not in ("pairwise_sample", "nn1")},
            "pdb3825": {k: v for k, v in joint["pdb3825"].items()
                        if k not in ("pairwise_sample", "nn1")},
            "cross_median": joint["cross_median"],
            "cross_mean": joint["cross_mean"],
        },
    }
    (OUT / "diversity_report.json").write_text(json.dumps(report, indent=2) + "\n")

    # ---- plots ----
    # 1) cumulative PCA variance (within-set)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for m, color, lab in (
        (m3800, ORANGE, f"selection_3800 (n={m3800['n']:,})"),
        (mpdb, NAVY, f"PDB plant 3825 (n={mpdb['n']:,})"),
    ):
        cum = np.asarray(m["cum_var"])
        ax.plot(np.arange(1, len(cum) + 1), cum, color=color, lw=2.2, label=lab)
    ax.axhline(0.5, color=GRAY, lw=1, ls="--")
    ax.axhline(0.8, color=GRAY, lw=1, ls=":")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative variance explained")
    ax.set_title("Within-set PCA: how many axes to cover variance")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "pca_cumulative_variance_within.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "pca_cumulative_variance_within.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2) pairwise distance densities (within-set standardized)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    vals = np.concatenate([m3800["pairwise_sample"], mpdb["pairwise_sample"]])
    xmax = float(np.quantile(vals, 0.995))
    grid = np.linspace(0, xmax, 512)
    kde_line(ax, m3800["pairwise_sample"], ORANGE,
             f"3800 median={m3800['median_pairwise']:.2f}", grid)
    kde_line(ax, mpdb["pairwise_sample"], NAVY,
             f"PDB3825 median={mpdb['median_pairwise']:.2f}", grid)
    ax.set_xlabel("Pairwise Euclidean distance (within-set z-scored emb.)")
    ax.set_ylabel("Density")
    ax.set_title("Global spread in native embedding space")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "pairwise_distance_within.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "pairwise_distance_within.pdf", bbox_inches="tight")
    plt.close(fig)

    # 3) NN1 densities
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    vals = np.concatenate([m3800["nn1"], mpdb["nn1"]])
    xmax = float(np.quantile(vals, 0.995))
    grid = np.linspace(0, xmax, 512)
    kde_line(ax, m3800["nn1"], ORANGE, f"3800 median NN1={m3800['median_nn1']:.2f}", grid)
    kde_line(ax, mpdb["nn1"], NAVY, f"PDB3825 median NN1={mpdb['median_nn1']:.2f}", grid)
    ax.set_xlabel("Distance to nearest neighbor (within-set z-scored emb.)")
    ax.set_ylabel("Density")
    ax.set_title("Local sparsity (higher ⇒ points less packed)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "nn1_distance_within.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "nn1_distance_within.pdf", bbox_inches="tight")
    plt.close(fig)

    # 4) joint pairwise
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    vals = np.concatenate([
        joint["sel3800"]["pairwise_sample"],
        joint["pdb3825"]["pairwise_sample"],
    ])
    xmax = float(np.quantile(vals, 0.995))
    grid = np.linspace(0, xmax, 512)
    kde_line(ax, joint["sel3800"]["pairwise_sample"], ORANGE,
             f"3800 median={joint['sel3800']['median_pairwise_joint']:.2f}", grid)
    kde_line(ax, joint["pdb3825"]["pairwise_sample"], NAVY,
             f"PDB3825 median={joint['pdb3825']['median_pairwise_joint']:.2f}", grid)
    ax.axvline(joint["cross_median"], color=GRAY, lw=1.4, ls="--",
               label=f"cross-set median={joint['cross_median']:.2f}")
    ax.set_xlabel("Pairwise Euclidean distance (pooled z-score + same space)")
    ax.set_ylabel("Density")
    ax.set_title("Spread on shared axes (joint StandardScaler)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "pairwise_distance_joint.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "pairwise_distance_joint.pdf", bbox_inches="tight")
    plt.close(fig)

    # 5) joint PC1–PC2 scatter
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    lab = joint["labels"]
    Xp = joint["Xp"]
    ax.scatter(Xp[lab == "pdb3825", 0], Xp[lab == "pdb3825", 1],
               s=6, c=NAVY, alpha=0.35, linewidths=0, rasterized=True,
               label=f"PDB3825 (n={mpdb['n']:,})")
    ax.scatter(Xp[lab == "sel3800", 0], Xp[lab == "sel3800", 1],
               s=6, c=ORANGE, alpha=0.35, linewidths=0, rasterized=True,
               label=f"selection_3800 (n={m3800['n']:,})")
    ax.set_xlabel("Joint PC1")
    ax.set_ylabel("Joint PC2")
    ax.set_title("Both sets in pooled PCA (for visualization; metrics use full dim)")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "joint_pca12_scatter.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "joint_pca12_scatter.pdf", bbox_inches="tight")
    plt.close(fig)

    # 6) bar comparison of key metrics (normalized to pdb=1)
    keys = [
        ("median_pairwise", "median pairwise d"),
        ("median_nn1", "median NN1"),
        ("rms_radius", "RMS radius"),
        ("participation_ratio_pca50", "participation ratio"),
        ("pcs_for_80pct_var", "PCs for 80% var"),
        ("median_pairwise_joint", "median pairwise (joint)"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    x = np.arange(len(keys))
    w = 0.36
    a_vals, b_vals = [], []
    for col, _ in keys:
        a_vals.append(float(summary.loc[summary.name == "sel3800", col].iloc[0]))
        b_vals.append(float(summary.loc[summary.name == "pdb3825", col].iloc[0]))
    # normalize to pdb for visual compare
    b_norm = [1.0] * len(keys)
    a_norm = [a / b if b else 0 for a, b in zip(a_vals, b_vals)]
    ax.bar(x - w / 2, a_norm, w, color=ORANGE, label="selection_3800 / PDB3825")
    ax.bar(x + w / 2, b_norm, w, color=NAVY, label="PDB3825 (=1)")
    ax.axhline(1.0, color=GRAY, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in keys], rotation=25, ha="right")
    ax.set_ylabel("Relative to PDB3825")
    ax.set_title(f"Diversity metrics (overall lean: {overall})")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "diversity_bars_relative.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "diversity_bars_relative.pdf", bbox_inches="tight")
    plt.close(fig)

    (OUT / "DIVERSITY_COMPARE_DONE").write_text(f"{overall}\n")
    print(summary.to_string(index=False), flush=True)
    print("WINS", wins, "OVERALL", overall, flush=True)
    print("DIVERSITY_COMPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
