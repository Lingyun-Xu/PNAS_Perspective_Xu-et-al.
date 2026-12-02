#!/usr/bin/env python3
"""Global pLDDT of the same AlphaFold DB entries in version 4 (48 model-organism proteomes, original study)
and version 6 (47 proteomes + Swiss-Prot, revision).

Entries are matched by AFDB entry id (accession + fragment number). Agreement: Pearson r, Spearman rho,
Lin's concordance correlation coefficient (CCC), mean difference (v6 - v4) with Bland-Altman 95% limits of
agreement and a paired Wilcoxon signed-rank test, overall, for identical vs changed sequences, by taxonomic
group and among the four plant proteomes (Kruskal-Wallis + Dunn-Holm on the per-entry difference).
Note: v4 global pLDDT was an average over atoms, v6 the mean over residues (AFDB release notes).
"""
import hashlib
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.stats import kruskal, mannwhitneyu, norm, pearsonr, rankdata, spearmanr, wilcoxon

BASE = Path("/path/to/project")
V4 = BASE / "AF2_model_proteome" / "AF2_48_model_oganisms.parquet"
V6 = BASE / "template_esm" / "campaign" / "v4v6" / "v6_plddt_for_v4v6.parquet"
OUT = BASE / "SI_2026" / "plddt_v4_vs_v6"
GROUP_ORDER = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Parasitic worms", "Viridiplantae"]
COLORS = {"Archaea": "#8c564b", "Bacteria": "#1f77b4", "Protist": "#9467bd", "Fungi": "#ff7f0e",
          "Animalia": "#d62728", "Parasitic worms": "#7f7f7f", "Viridiplantae": "#2ca02c"}


def md5(s):
    return hashlib.md5(str(s).replace(";", "").upper().encode()).hexdigest()


def ccc(x, y):
    mx, my = x.mean(), y.mean()
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (mx - my) ** 2)


def agreement(df):
    x, y = df.plddt_v4.to_numpy(float), df.plddt_v6.to_numpy(float)
    d = y - x
    r, _ = pearsonr(x, y)
    rho, _ = spearmanr(x, y)
    w = wilcoxon(d[d != 0]) if (d != 0).sum() > 10 else None
    sd = d.std(ddof=1)
    return {"n": len(df), "pearson_r": r, "spearman_rho": rho, "lin_ccc": ccc(x, y),
            "mean_v4": x.mean(), "mean_v6": y.mean(), "mean_diff_v6_minus_v4": d.mean(),
            "mean_diff_95ci": 1.96 * sd / np.sqrt(len(d)), "median_diff": np.median(d),
            "loa_low": d.mean() - 1.96 * sd, "loa_high": d.mean() + 1.96 * sd,
            "median_abs_diff": np.median(np.abs(d)), "frac_abs_diff_gt5": (np.abs(d) > 5).mean(),
            "frac_cross_70": ((x >= 70) != (y >= 70)).mean(), "wilcoxon_p": w.pvalue if w else np.nan}


def dunn_holm(groups):
    """Dunn's test (tie-corrected) with Holm adjustment; groups: dict name -> values."""
    names = list(groups)
    allv = np.concatenate([groups[k] for k in names])
    ranks = rankdata(allv)
    n = len(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12 * (n - 1))
    pos, mean_rank, size = 0, {}, {}
    for k in names:
        m = len(groups[k])
        mean_rank[k], size[k] = ranks[pos:pos + m].mean(), m
        pos += m
    rows = []
    for a, b in combinations(names, 2):
        se = np.sqrt((n * (n + 1) / 12 - tie) * (1 / size[a] + 1 / size[b]))
        z = (mean_rank[a] - mean_rank[b]) / se
        rows.append([a, b, z, 2 * norm.sf(abs(z))])
    t = pd.DataFrame(rows, columns=["group_a", "group_b", "z", "p"]).sort_values("p").reset_index(drop=True)
    m = len(t)
    t["p_holm"] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * t.p.to_numpy()))
    return t


def cliff(a, b):
    u = mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v4 = pd.read_parquet(V4, columns=["AAseq_one_letter_code", "plddt", "db_accession", "organism_scientific",
                                      "ncbi_taxonomy_id", "pdbx_PDB_id_code"])
    v4 = v4.rename(columns={"plddt": "plddt_v4", "organism_scientific": "organism_v4"})
    v4["plddt_v4"] = pd.to_numeric(v4.plddt_v4, errors="coerce")
    v4 = v4[v4.plddt_v4.notna()]
    v4["entry"] = v4.pdbx_PDB_id_code.astype(str)
    bad = ~v4.entry.str.match(r"^AF-.+-F\d+$")
    v4.loc[bad, "entry"] = "AF-" + v4.loc[bad, "db_accession"].astype(str) + "-F1"
    v4["seq_md5_v4"] = v4.AAseq_one_letter_code.map(md5)
    v4 = v4.drop(columns="AAseq_one_letter_code").drop_duplicates("entry")
    v6 = pd.read_parquet(V6)
    v6["order"] = v6.source_v6.map({"proteome": 0, "swissprot": 1})
    v6 = v6.sort_values("order").drop_duplicates("afdb_entry_id").rename(columns={"afdb_entry_id": "entry"})
    keep6 = ["entry", "plddt_v6", "seq_md5_v6", "tax_group7", "source_v6", "organism_scientific"]
    df = v4.merge(v6[keep6], on="entry", how="inner")
    df["match"] = "entry id"
    # second tier: same sequence in the same organism under a new accession (proteome version changes)
    rest4 = v4[~v4.entry.isin(df.entry)].copy()
    rest6 = v6[~v6.entry.isin(df.entry)].copy()
    rest4["taxid"] = pd.to_numeric(rest4.ncbi_taxonomy_id, errors="coerce")
    rest6["taxid"] = pd.to_numeric(rest6.ncbi_taxonomy_id, errors="coerce")
    rest6 = rest6.drop_duplicates(["seq_md5_v6", "taxid"], keep=False)
    rest4 = rest4.drop_duplicates(["seq_md5_v4", "taxid"], keep=False)
    by_seq = rest4.merge(rest6[keep6 + ["taxid"]].rename(columns={"entry": "entry_v6"}),
                         left_on=["seq_md5_v4", "taxid"], right_on=["seq_md5_v6", "taxid"], how="inner")
    by_seq["match"] = "same sequence, new accession"
    print(f"matched by entry id {len(df):,}; additionally by identical sequence {len(by_seq):,}")
    df = pd.concat([df, by_seq.drop(columns=["taxid"])], ignore_index=True, sort=False)
    df["same_sequence"] = df.seq_md5_v4.eq(df.seq_md5_v6)
    unmatched = v4[~v4.entry.isin(df.entry)]
    acc_in_v6 = unmatched.db_accession.astype(str).isin(set(v6.db_accession.astype(str)))
    um = unmatched.assign(accession_in_v6=acc_in_v6).groupby("organism_v4").agg(
        v4_entries=("entry", "size"), accession_in_v6=("accession_in_v6", "sum"))
    um["v4_total"] = v4.groupby("organism_v4").size().reindex(um.index)
    um.sort_values("v4_entries", ascending=False).to_csv(OUT / "unmatched_v4_entries_by_organism.tsv", sep="\t")
    print("unmatched v4 entries", len(unmatched), "of which accession present in v6", int(acc_in_v6.sum()))
    print(um.sort_values("v4_entries", ascending=False).head(12).to_string())
    df["tax_group7"] = df.tax_group7.fillna("unassigned").replace({"Parasitic Worms": "Parasitic worms"})
    print(f"v4 entries {len(v4):,}  v6 entries {len(v6):,}  shared {len(df):,}  "
          f"identical sequence {int(df.same_sequence.sum()):,}  from v6 Swiss-Prot {int(df.source_v6.eq('swissprot').sum()):,}")
    rows = [{"subset": "all shared entries", **agreement(df)},
            {"subset": "identical sequence", **agreement(df[df.same_sequence])},
            {"subset": "changed sequence", **agreement(df[~df.same_sequence])},
            {"subset": "matched by sequence (new accession)", **agreement(df[df.match.ne("entry id")])}]
    for g in GROUP_ORDER:
        sub = df[df.tax_group7.eq(g)]
        if len(sub) > 20:
            rows.append({"subset": f"group: {g}", **agreement(sub)})
    plants = df[df.tax_group7.eq("Viridiplantae")]
    for org, sub in plants.groupby("organism_v4"):
        rows.append({"subset": f"plant: {org}", **agreement(sub)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "plddt_v4_vs_v6_summary.tsv", sep="\t", index=False)
    df["diff"] = df.plddt_v6 - df.plddt_v4
    df[["entry", "db_accession", "organism_v4", "tax_group7", "plddt_v4", "plddt_v6", "diff", "same_sequence",
        "source_v6"]].to_csv(OUT / "plddt_v4_vs_v6_entries.tsv.gz", sep="\t", index=False)

    tests = []
    same = df[df.same_sequence]
    gvals = {g: same.loc[same.tax_group7.eq(g), "diff"].to_numpy() for g in GROUP_ORDER if same.tax_group7.eq(g).sum() > 20}
    h = kruskal(*gvals.values())
    tests.append({"test": "Kruskal-Wallis, v6-v4 difference across groups (identical sequences)",
                  "statistic": h.statistic, "p": h.pvalue, "n": sum(len(v) for v in gvals.values())})
    for g, v in gvals.items():
        if g != "Viridiplantae":
            d, p = cliff(gvals["Viridiplantae"], v)
            tests.append({"test": f"Mann-Whitney, difference Viridiplantae vs {g}", "statistic": d, "p": p,
                          "n": len(gvals["Viridiplantae"]) + len(v), "note": "statistic = Cliff's delta (plants vs group)"})
    pvals = {o: same.loc[same.organism_v4.eq(o), "diff"].to_numpy() for o in plants.organism_v4.unique()}
    h = kruskal(*pvals.values())
    tests.append({"test": "Kruskal-Wallis, v6-v4 difference among the four plant proteomes (identical sequences)",
                  "statistic": h.statistic, "p": h.pvalue, "n": sum(len(v) for v in pvals.values())})
    pd.DataFrame(tests).to_csv(OUT / "plddt_v4_vs_v6_tests.tsv", sep="\t", index=False)
    dunn_holm(gvals).to_csv(OUT / "dunn_groups_difference.tsv", sep="\t", index=False)
    dunn_holm(pvals).to_csv(OUT / "dunn_plants_difference.tsv", sep="\t", index=False)

    # figure
    a = summary.iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5))
    ax = axes[0][0]
    h2 = ax.hist2d(df.plddt_v4, df.plddt_v6, bins=200, range=[[20, 100], [20, 100]], cmap="viridis", norm=LogNorm(), cmin=1)
    ax.plot([20, 100], [20, 100], color="black", lw=1, ls="--")
    fig.colorbar(h2[3], ax=ax, fraction=0.046, pad=0.03, label="entries per bin")
    ax.set_xlabel("Global pLDDT, AFDB v4")
    ax.set_ylabel("Global pLDDT, AFDB v6")
    ax.set_title("a  Same entries in AFDB v4 and v6", loc="left")
    ax.text(0.03, 0.97, f"n = {int(a.n):,} shared entries\nPearson r = {a.pearson_r:.3f}\nSpearman ρ = {a.spearman_rho:.3f}\n"
            f"Lin's CCC = {a.lin_ccc:.3f}\nmean v6 − v4 = {a.mean_diff_v6_minus_v4:+.2f} "
            f"(95% LoA {a.loa_low:+.1f} to {a.loa_high:+.1f})",
            transform=ax.transAxes, va="top", fontsize=9, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
    ax = axes[0][1]
    mean = (df.plddt_v4 + df.plddt_v6) / 2
    h2 = ax.hist2d(mean, df["diff"], bins=200, range=[[20, 100], [-30, 30]], cmap="viridis", norm=LogNorm(), cmin=1)
    for yv, st in ((a.mean_diff_v6_minus_v4, "-"), (a.loa_low, "--"), (a.loa_high, "--")):
        ax.axhline(yv, color="black", lw=1, ls=st)
    fig.colorbar(h2[3], ax=ax, fraction=0.046, pad=0.03, label="entries per bin")
    ax.set_xlabel("Mean of v4 and v6 pLDDT")
    ax.set_ylabel("v6 − v4 pLDDT")
    ax.set_title("b  Bland–Altman: difference vs mean", loc="left")
    ax = axes[1][0]
    groups = [g for g in GROUP_ORDER if g in gvals]
    bp = ax.boxplot([df.loc[df.tax_group7.eq(g), "diff"] for g in groups], showfliers=False, patch_artist=True)
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(COLORS[g])
        patch.set_alpha(0.7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_ylabel("v6 − v4 pLDDT")
    ax.set_title("c  Change by taxonomic group", loc="left")
    ax = axes[1][1]
    sub = summary[summary.subset.str.startswith(("group:", "plant:"))].reset_index(drop=True)
    labels = sub.subset.str.replace("group: ", "").str.replace("plant: ", "plant: ")
    ypos = np.arange(len(sub))[::-1]
    cols = ["#2ca02c" if s.startswith("plant") or "Viridiplantae" in s else "#555555" for s in sub.subset]
    ax.scatter(sub.spearman_rho, ypos, c=cols, s=40, zorder=3, label="Spearman ρ")
    ax.scatter(sub.lin_ccc, ypos, facecolors="none", edgecolors=cols, s=40, zorder=3, label="Lin's CCC")
    for y, r, nn in zip(ypos, sub.spearman_rho, sub.n):
        ax.text(1.0005, y, f"n={int(nn):,}", va="center", fontsize=7)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(max(0.97, min(sub.spearman_rho.min(), sub.lin_ccc.min()) - 0.002), 1.0)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_xlabel("Agreement, v4 vs v6")
    ax.set_title("d  Agreement by group and plant proteome", loc="left")
    for axx in axes.flat:
        axx.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "plddt_v4_vs_v6.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "plddt_v4_vs_v6.pdf", bbox_inches="tight")
    pd.set_option("display.width", 250)
    print(summary.round(4).to_string(index=False))
    print(pd.DataFrame(tests).to_string(index=False))


if __name__ == "__main__":
    main()
