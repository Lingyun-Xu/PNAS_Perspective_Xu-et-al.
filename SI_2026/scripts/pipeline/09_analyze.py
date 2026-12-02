"""Calibration plots and tests: mapped pLDDT vs lDDT-Cα for the SIFTS-primary set."""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/path/to/server_data/sifts_accuracy")
ORDER7 = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Parasitic Worms", "Viridiplantae"]
COLORS = {
    "Archaea": "#7f7f7f", "Bacteria": "#1f77b4", "Protist": "#9467bd", "Fungi": "#ff7f0e",
    "Animalia": "#d62728", "Parasitic Worms": "#8c564b", "Viridiplantae": "#2ca02c",
}
N_REP = 1000


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = 0
    for x in a:
        gt += np.sum(x > b) - np.sum(x < b)
    return gt / (len(a) * len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(ROOT / "lddt/lddt_primary.tsv"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.inp, sep="\t")
    ok = df[df.status == "ok"].copy()
    lines = [f"input {args.inp}", f"rows {len(df):,} ok {len(ok):,}",
             str(df.status.value_counts().to_string()), ""]
    lines.append("n ok by group:\n" + ok.tax_group7.value_counts().reindex(ORDER7).to_string() + "\n")

    rows = []
    for g in ORDER7:
        s = ok[ok.tax_group7 == g]
        if s.empty:
            continue
        rho, p = stats.spearmanr(s.plddt_mapped, s.lddt_ca, nan_policy="omit")
        r, pp = stats.pearsonr(s.dropna(subset=["plddt_mapped", "lddt_ca"]).plddt_mapped,
                               s.dropna(subset=["plddt_mapped", "lddt_ca"]).lddt_ca) if len(s) > 3 else (np.nan, np.nan)
        rows.append({"tax_group7": g, "n": len(s), "median_lddt": s.lddt_ca.median(),
                     "median_plddt_mapped": s.plddt_mapped.median(), "median_rmsd": s.rmsd_ca.median(),
                     "spearman": rho, "spearman_p": p, "pearson": r})
        lines.append(f"{g:16s} n={len(s):5d}  median lDDT {s.lddt_ca.median():.3f}  "
                     f"median mapped pLDDT {s.plddt_mapped.median():.1f}  Spearman {rho:.3f}")
    all_rho, all_p = stats.spearmanr(ok.plddt_mapped, ok.lddt_ca, nan_policy="omit")
    lines.append(f"\noverall Spearman mapped-pLDDT vs lDDT: {all_rho:.3f} p={all_p:.2e} n={len(ok)}")
    pd.DataFrame(rows).to_csv(out / "lddt_by_group.csv", index=False)

    groups = {g: ok.loc[ok.tax_group7 == g, "lddt_ca"].dropna().to_numpy()
              for g in ORDER7 if (ok.tax_group7 == g).any()}
    usable = {g: v for g, v in groups.items() if len(v) >= 10}
    if len(usable) >= 2:
        h, pkw = stats.kruskal(*usable.values())
        lines.append(f"\nKruskal-Wallis lDDT across {list(usable)}: H={h:.1f} p={pkw:.2e}")
        lines.append("Parasitic Worms n is too small for a well-powered group test "
                     f"(n={len(groups.get('Parasitic Worms', []))} in the primary set).")
        pair_rows = []
        names = list(usable)
        ps = []
        pairs = list(combinations(names, 2))
        for a, b in pairs:
            _, p = stats.mannwhitneyu(usable[a], usable[b], alternative="two-sided")
            ps.append(p)
            pair_rows.append({"a": a, "b": b, "p_raw": p, "cliffs_delta": cliffs_delta(usable[a], usable[b]),
                              "n_a": len(usable[a]), "n_b": len(usable[b])})
        adj = holm(ps)
        for r, p_adj in zip(pair_rows, adj):
            r["p_holm"] = p_adj
        pd.DataFrame(pair_rows).to_csv(out / "lddt_pairwise.csv", index=False)

        n_bal = min(500, min(len(v) for v in usable.values()))
        rng = np.random.default_rng(0)
        p_bal = []
        for _ in range(N_REP):
            samp = [rng.choice(v, n_bal, replace=False) for v in usable.values()]
            _, pb = stats.kruskal(*samp)
            p_bal.append(pb)
        lines.append(f"balanced subsample n={n_bal} x {N_REP} Kruskal p<0.05 in "
                     f"{np.mean(np.array(p_bal) < 0.05):.1%} of reps (median p={np.median(p_bal):.2e})")

        no_worm = {g: v for g, v in usable.items() if g != "Parasitic Worms"}
        if len(no_worm) >= 2:
            n2 = min(500, min(len(v) for v in no_worm.values()))
            p2 = []
            for _ in range(N_REP):
                samp = [rng.choice(v, n2, replace=False) for v in no_worm.values()]
                _, pb = stats.kruskal(*samp)
                p2.append(pb)
            h2, pk2 = stats.kruskal(*no_worm.values())
            lines.append(f"without worms: KW H={h2:.1f} p={pk2:.2e}; balanced n={n2} p<0.05 in "
                         f"{np.mean(np.array(p2) < 0.05):.1%}")

    bins = [0, 50, 70, 90, 100]
    labels = ["<50", "50-70", "70-90", "90-100"]
    ok["plddt_bin"] = pd.cut(ok.plddt_mapped, bins=bins, labels=labels, right=False)
    cal = ok.groupby(["tax_group7", "plddt_bin"], observed=False).lddt_ca.agg(["median", "mean", "count"]).reset_index()
    cal.to_csv(out / "lddt_calibration_bins.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for g in ORDER7:
        s = ok[ok.tax_group7 == g]
        if s.empty:
            continue
        ax.scatter(s.plddt_mapped, s.lddt_ca, s=8, alpha=0.35, c=COLORS[g], label=f"{g} n={len(s)}",
                   linewidths=0)
    ax.plot([0, 100], [0, 1], ls="--", c="0.5", lw=1)
    ax.set_xlabel("mean pLDDT on scored residues")
    ax.set_ylabel("lDDT-Cα")
    ax.set_xlim(20, 100)
    ax.set_ylim(0.2, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("AFDB v6 vs PDB (SIFTS primary, 47 proteomes)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"plddt_vs_lddt.{ext}", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    x = np.arange(len(labels))
    for i, g in enumerate(["Viridiplantae", "Animalia", "Fungi", "Bacteria"]):
        s = cal[cal.tax_group7 == g]
        y = [float(s.loc[s.plddt_bin == b, "median"].values[0]) if (s.plddt_bin == b).any() else np.nan
             for b in labels]
        ax.plot(x, y, marker="o", color=COLORS[g], label=g)
    ax.set_xticks(x, labels)
    ax.set_xlabel("mapped pLDDT bin")
    ax.set_ylabel("median lDDT-Cα")
    ax.set_ylim(0.3, 1.0)
    ax.legend(frameon=False)
    ax.set_title("Does the same pLDDT mean the same lDDT?")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"lddt_calibration_by_group.{ext}", dpi=200)
    plt.close(fig)

    (out / "lddt_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"wrote figures in {out}", flush=True)


if __name__ == "__main__":
    main()
