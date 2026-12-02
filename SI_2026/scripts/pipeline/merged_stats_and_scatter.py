"""Merged 47 proteomes + Swiss-Prot (7 groups): summary table, density peaks, group tests, pLDDT vs MSA depth.

Outputs in --out:
  merged_7groups_summary.csv          n, median, IQR, mean, pLDDT bands, KDE density peaks per group
  merged_7groups_pairwise.csv         Dunn (Holm) + Cliff's delta + balanced-subsample check per pair
  merged_7groups_proteome_level.csv   Dunn (Holm) on per-proteome medians (47 proteomes only)
  merged_7groups_tests.txt            omnibus tests and notes
  plddt_vs_msa_depth_merged.png/pdf   hexbin scatter, all proteins and per group
  plddt_vs_msa_depth_correlations.csv Spearman and Pearson (log10 depth) overall, per group, per source

Group sizes differ ~20-fold and the pLDDT distributions are skewed or bimodal, so the tests are rank based
(Kruskal-Wallis + Dunn), effect sizes are n-independent (Cliff's delta), and every pair is re-tested on
equal-size random subsamples. Proteins within a proteome are not independent, so the 47 per-proteome
medians are tested as well.

Usage: python merged_stats_and_scatter.py [--out /path/to/server_data/afdb_v6/figures]
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from plot_merged_7groups import build_merged
from plot_plddt_density import BASE, COLORS

ORDER7 = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Parasitic Worms", "Viridiplantae"]
BW_FACTOR = 0.08
BIN = 0.05
N_SUB, N_REP = 1000, 1000


def kde_peaks(vals, factor):
    """KDE peaks (Gaussian kernel sd = factor * sd(vals), same as the density plot)."""
    edges = np.arange(0, 100 + BIN, BIN)
    hist, _ = np.histogram(vals, bins=edges, density=True)
    dens = gaussian_filter1d(hist, sigma=factor * vals.std() / BIN, mode="constant")
    centers = (edges[:-1] + edges[1:]) / 2
    idx, prop = find_peaks(dens, prominence=0.05 * dens.max())
    order = np.argsort(-dens[idx])
    return [(round(float(centers[idx[i]]), 1), round(float(dens[idx[i]]), 4)) for i in order]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def dunn(groups):
    """Dunn's test with tie correction; returns {(a, b): (z, p)} using global ranks."""
    names = list(groups)
    allv = np.concatenate([groups[g] for g in names])
    ranks = stats.rankdata(allv)
    n_total = len(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12 * (n_total - 1))
    var = n_total * (n_total + 1) / 12 - tie
    mean_rank, start = {}, 0
    for g in names:
        n = len(groups[g])
        mean_rank[g] = ranks[start:start + n].mean()
        start += n
    out = {}
    for a, b in combinations(names, 2):
        z = (mean_rank[a] - mean_rank[b]) / np.sqrt(var * (1 / len(groups[a]) + 1 / len(groups[b])))
        out[(a, b)] = (z, 2 * stats.norm.sf(abs(z)))
    return out, mean_rank


def cliffs_delta(x, y):
    """P(x > y) - P(x < y) via Mann-Whitney U."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").statistic
    return 2 * u / (len(x) * len(y)) - 1


def magnitude(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def summary_table(df):
    rows = []
    for g in ORDER7:
        sub = df[df.tax_group7 == g]
        v = sub.plddt_global.to_numpy(float)
        peaks = kde_peaks(v, BW_FACTOR)
        peaks_wide = kde_peaks(v, BW_FACTOR * 1.5)
        rows.append({
            "group": g, "n_proteins": len(v),
            "n_from_proteomes": int((sub.source == "proteome").sum()),
            "n_from_swissprot_only": int((sub.source == "swissprot").sum()),
            "n_proteomes": int(sub.proteome.nunique()),
            "median_plddt": round(float(np.median(v)), 2),
            "q25": round(float(np.percentile(v, 25)), 2), "q75": round(float(np.percentile(v, 75)), 2),
            "mean_plddt": round(float(v.mean()), 2), "sd": round(float(v.std()), 2),
            "frac_lt50": round(float((v < 50).mean()), 4), "frac_50_70": round(float(((v >= 50) & (v < 70)).mean()), 4),
            "frac_70_90": round(float(((v >= 70) & (v < 90)).mean()), 4), "frac_ge90": round(float((v >= 90).mean()), 4),
            "n_peaks": len(peaks),
            "peak_plddt": "; ".join(f"{p}" for p, _ in peaks),
            "peak_density": "; ".join(f"{h}" for _, h in peaks),
            "main_peak_plddt": peaks[0][0],
            "n_peaks_wider_bw": len(peaks_wide),
            "peak_plddt_wider_bw": "; ".join(f"{p}" for p, _ in peaks_wide),
        })
    return pd.DataFrame(rows)


def group_tests(df, out, notes):
    groups = {g: df.loc[df.tax_group7 == g, "plddt_global"].to_numpy(float) for g in ORDER7}
    n_total = sum(len(v) for v in groups.values())
    h, p = stats.kruskal(*groups.values())
    eps2 = h / (n_total - 1)
    notes.append(f"Kruskal-Wallis (protein level, N={n_total:,}): H={h:,.1f}, df=6, p={p:.3g}, epsilon^2={eps2:.4f}")
    w = welch_anova(groups)
    notes.append(f"Welch ANOVA on means (unequal variances): F={w[0]:,.1f}, df=(6, {w[1]:.0f}), p={w[2]:.3g}")

    dn, mean_rank = dunn(groups)
    pairs = list(dn)
    p_holm = holm([dn[k][1] for k in pairs])
    rng = np.random.default_rng(0)
    sub_sig = {k: 0 for k in pairs}
    sub_delta = {k: [] for k in pairs}
    for _ in range(N_REP):
        draws = {g: rng.choice(v, N_SUB, replace=False) for g, v in groups.items()}
        ps = [stats.mannwhitneyu(draws[a], draws[b], method="asymptotic").pvalue for a, b in pairs]
        for k, padj in zip(pairs, holm(ps)):
            sub_sig[k] += padj < 0.05
        for a, b in pairs:
            sub_delta[(a, b)].append(cliffs_delta(draws[a], draws[b]))
    rows = []
    for k, ph in zip(pairs, p_holm):
        a, b = k
        d = cliffs_delta(groups[a], groups[b])
        rows.append({"group_a": a, "group_b": b, "n_a": len(groups[a]), "n_b": len(groups[b]),
                     "median_a": round(float(np.median(groups[a])), 2), "median_b": round(float(np.median(groups[b])), 2),
                     "median_diff_a_minus_b": round(float(np.median(groups[a]) - np.median(groups[b])), 2),
                     "dunn_z": round(dn[k][0], 2), "dunn_p_holm": ph,
                     "cliffs_delta_a_vs_b": round(d, 4), "effect_size": magnitude(d),
                     f"balanced_n{N_SUB}_frac_sig_holm": round(sub_sig[k] / N_REP, 3),
                     f"balanced_n{N_SUB}_delta_2.5pct": round(float(np.percentile(sub_delta[k], 2.5)), 4),
                     f"balanced_n{N_SUB}_delta_97.5pct": round(float(np.percentile(sub_delta[k], 97.5)), 4)})
    pd.DataFrame(rows).to_csv(out / "merged_7groups_pairwise.csv", index=False)

    med = (df[df.source == "proteome"].groupby(["proteome", "tax_group7"]).plddt_global.median().reset_index())
    pg = {g: med.loc[med.tax_group7 == g, "plddt_global"].to_numpy() for g in ORDER7}
    h2, p2 = stats.kruskal(*pg.values())
    notes.append(f"Kruskal-Wallis on per-proteome medians (47 proteomes, n per group "
                 f"{ {g: len(v) for g, v in pg.items()} }): H={h2:.2f}, p={p2:.3g}")
    dn2, _ = dunn(pg)
    ph2 = holm([dn2[k][1] for k in dn2])
    pd.DataFrame([{"group_a": a, "group_b": b, "n_a": len(pg[a]), "n_b": len(pg[b]),
                   "median_of_medians_a": round(float(np.median(pg[a])), 2),
                   "median_of_medians_b": round(float(np.median(pg[b])), 2),
                   "dunn_z": round(dn2[(a, b)][0], 2), "dunn_p_holm": p}
                  for (a, b), p in zip(dn2, ph2)]).to_csv(out / "merged_7groups_proteome_level.csv", index=False)


def welch_anova(groups):
    n = np.array([len(v) for v in groups.values()], float)
    m = np.array([v.mean() for v in groups.values()])
    var = np.array([v.var(ddof=1) for v in groups.values()])
    w = n / var
    mw = (w * m).sum() / w.sum()
    k = len(n)
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = (((1 - w / w.sum()) ** 2) / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    f = a / b
    df2 = (k ** 2 - 1) / (3 * tmp)
    return f, df2, stats.f.sf(f, k - 1, df2)


def correlations(df):
    rows = []
    subsets = [("all", "all", df)]
    subsets += [("group", g, df[df.tax_group7 == g]) for g in ORDER7]
    subsets += [("source", s, df[df.source == s]) for s in ("proteome", "swissprot")]
    for kind, name, sub in subsets:
        sub = sub[sub.msa_raw_depth.notna()]
        x = np.log10(sub.msa_raw_depth.to_numpy(float) + 1)
        y = sub.plddt_global.to_numpy(float)
        rho, p_rho = stats.spearmanr(x, y)
        r, p_r = stats.pearsonr(x, y)
        se = 1.06 / np.sqrt(len(x) - 3)
        lo, hi = np.tanh(np.arctanh(rho) - 1.96 * se), np.tanh(np.arctanh(rho) + 1.96 * se)
        rows.append({"subset": kind, "name": name, "n": len(x), "spearman_rho": round(rho, 4),
                     "spearman_95ci": f"{lo:.4f}-{hi:.4f}", "spearman_p": p_rho,
                     "pearson_r_log10depth": round(r, 4), "pearson_p": p_r,
                     "median_msa_depth": float(np.median(sub.msa_raw_depth))})
    return pd.DataFrame(rows)


def running_median(x, y, bins):
    idx = np.digitize(x, bins)
    xs, ys = [], []
    for i in range(1, len(bins)):
        sel = idx == i
        if sel.sum() >= 50:
            xs.append((bins[i - 1] + bins[i]) / 2)
            ys.append(np.median(y[sel]))
    return np.array(xs), np.array(ys)


def scatter(df, corr, out):
    d = df[df.msa_raw_depth.notna()]
    x = np.log10(d.msa_raw_depth.to_numpy(float) + 1)
    y = d.plddt_global.to_numpy(float)
    bins = np.linspace(0, x.max(), 41)
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 6, width_ratios=[1.3, 1.3, 1, 1, 1, 1])
    ax = fig.add_subplot(gs[:, :2])
    hb = ax.hexbin(x, y, gridsize=90, bins="log", cmap="viridis", mincnt=1, extent=(0, x.max(), 0, 100))
    fig.colorbar(hb, ax=ax, label="proteins per hexagon (log)")
    for g in ORDER7:
        sel = (d.tax_group7 == g).to_numpy()
        mx, my = running_median(x[sel], y[sel], bins)
        ax.plot(mx, my, color=COLORS[g], lw=2, label=g)
    c = corr.iloc[0]
    ax.set_title(f"All proteins (n={int(c.n):,}): Spearman rho={c.spearman_rho:.3f}, "
                 f"Pearson r(log10)={c.pearson_r_log10depth:.3f}", fontsize=10)
    ax.set_xlabel("log10(MSA depth + 1)")
    ax.set_ylabel("Global pLDDT (AFDB v6)")
    ax.legend(fontsize=8, title="running median", title_fontsize=8, loc="lower right")
    for i, g in enumerate(ORDER7):
        a = fig.add_subplot(gs[i // 4, 2 + i % 4])
        sel = (d.tax_group7 == g).to_numpy()
        a.hexbin(x[sel], y[sel], gridsize=45, bins="log", cmap="viridis", mincnt=1, extent=(0, x.max(), 0, 100))
        mx, my = running_median(x[sel], y[sel], bins)
        a.plot(mx, my, color="red", lw=1.5)
        cg = corr[(corr.subset == "group") & (corr.name == g)].iloc[0]
        a.set_title(f"{g} (n={int(cg.n):,})\nrho={cg.spearman_rho:.3f}", fontsize=9)
        a.tick_params(labelsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"plddt_vs_msa_depth_merged.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = build_merged(verbose=False)
    notes = [f"merged proteins: {len(df):,}; msa depth missing: {int(df.msa_raw_depth.isna().sum())}; "
             f"msa depth max: {df.msa_raw_depth.max():.0f}",
             f"density peaks: Gaussian KDE, kernel sd = {BW_FACTOR} x group sd (as in the density figure), "
             "peaks with prominence >= 5% of the group's maximum density; repeated at 1.5x bandwidth"]

    summ = summary_table(df)
    summ.to_csv(out / "merged_7groups_summary.csv", index=False)
    print(summ[["group", "n_proteins", "median_plddt", "n_peaks", "peak_plddt", "peak_plddt_wider_bw"]].to_string(index=False))

    group_tests(df, out, notes)
    corr = correlations(df)
    corr.to_csv(out / "plddt_vs_msa_depth_correlations.csv", index=False)
    print(corr[["name", "n", "spearman_rho", "pearson_r_log10depth", "median_msa_depth"]].to_string(index=False))
    scatter(df, corr, out)

    (out / "merged_7groups_tests.txt").write_text("\n".join(notes) + "\n")
    print("\n".join(notes))
    print(pd.read_csv(out / "merged_7groups_pairwise.csv").iloc[:, [0, 1, 6, 8, 9, 10, 11]].to_string(index=False))
    print(pd.read_csv(out / "merged_7groups_proteome_level.csv").to_string(index=False))


if __name__ == "__main__":
    main()
