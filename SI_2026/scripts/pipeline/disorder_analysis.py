"""Disorder vs pLDDT analysis for the 48 AFDB v6 proteomes (AIUPred).

Inputs:  /path/to/server_data/afdb_v6/AF2_48_proteomes_v6.parquet
         /path/to/server_data/disorder/disorder_aiupred.parquet
         /path/to/server_data/disorder/disorder_adopt_subset.parquet   (optional)
Outputs: /path/to/server_data/disorder/results/  figures (png+pdf), tables (csv), summary.txt
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

V6 = Path("/path/to/server_data/afdb_v6/AF2_48_proteomes_v6.parquet")
DISORDER = Path("/path/to/server_data/disorder/disorder_aiupred.parquet")
ADOPT = Path("/path/to/server_data/disorder/disorder_adopt_subset.parquet")
OUT = Path("/path/to/server_data/disorder/results")

ORDER = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Viridiplantae"]
COLORS = {"Archaea": "#8c564b", "Bacteria": "#1f77b4", "Protist": "#9467bd",
          "Fungi": "#ff7f0e", "Animalia": "#d62728", "Viridiplantae": "#2ca02c"}
V6_COLS = ["afdb_entry_id", "db_accession", "organism_scientific", "superkingdom", "proteome_tar",
           "plddt_global", "length", "n_templates", "msa_raw_depth", "is_swissprot"]

summary_lines = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    summary_lines.append(line)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load():
    v6 = pq.read_table(V6, columns=V6_COLS).to_pandas()
    v6["superkingdom"] = v6.superkingdom.str.strip()
    iu_cols = [c for c in pq.read_schema(DISORDER).names if c != "disorder_per_residue"]
    iu = pq.read_table(DISORDER, columns=iu_cols).to_pandas().drop(columns=["length"])
    df = v6.merge(iu, on="afdb_entry_id", how="inner")
    df = df[df.superkingdom.isin(ORDER) & df.disorder_error.isna()].copy()
    df["has_template"] = (df.n_templates > 0).astype(int)
    df["log_msa"] = np.log10(df.msa_raw_depth.clip(lower=1))
    df["log_len"] = np.log10(df.length)
    df["is_plant"] = (df.superkingdom == "Viridiplantae").astype(int)
    df["proteome"] = df.proteome_tar.str.replace(r"_v6.*", "", regex=True)
    say(f"proteins analysed: {len(df):,} from {df.proteome.nunique()} proteomes;",
        f"AIUPred/pLDDT length mismatches: {int((~df.length_matches_plddt).sum())};",
        f"missing MSA depth: {int(df.msa_raw_depth.isna().sum())}")
    return df


def binned(x, y, bins):
    idx = np.digitize(x, bins) - 1
    rows = []
    for b in range(len(bins) - 1):
        v = y[idx == b]
        if len(v) >= 30:
            rows.append(((bins[b] + bins[b + 1]) / 2, np.median(v), *np.percentile(v, [25, 75]), len(v)))
    return pd.DataFrame(rows, columns=["x", "median", "q25", "q75", "n"])


def fig_d1(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    bins = np.linspace(0, 1, 21)
    rows = []
    for sk in ORDER:
        d = df[df.superkingdom == sk]
        b = binned(d.frac_disordered.values, d.plddt_global.values, bins)
        axes[0].plot(b.x, b["median"], color=COLORS[sk], label=sk, lw=2)
        axes[0].fill_between(b.x, b.q25, b.q75, color=COLORS[sk], alpha=0.12)
        rows.append(b.assign(superkingdom=sk))
    axes[0].set_xlabel("Fraction of residues disordered (AIUPred > 0.5)")
    axes[0].set_ylabel("Global pLDDT (median, IQR)")
    axes[0].legend(frameon=False, fontsize=8)
    data = [df.loc[df.superkingdom == sk, "frac_disordered"].values for sk in ORDER]
    bp = axes[1].boxplot(data, showfliers=False, patch_artist=True, medianprops={"color": "black"})
    for patch, sk in zip(bp["boxes"], ORDER):
        patch.set_facecolor(COLORS[sk])
        patch.set_alpha(0.6)
    axes[1].set_xticks(range(1, len(ORDER) + 1), ORDER, rotation=40, ha="right")
    axes[1].set_ylabel("Fraction disordered")
    fig.tight_layout()
    save(fig, "D1_plddt_vs_disorder")
    pd.concat(rows).to_csv(OUT / "D1_binned.csv", index=False)
    tab = df.groupby("superkingdom").agg(
        proteins=("afdb_entry_id", "size"),
        median_frac_disordered=("frac_disordered", "median"),
        mean_frac_disordered=("frac_disordered", "mean"),
        frac_with_idr30=("n_idr_30", lambda s: float((s > 0).mean())),
    ).reindex(ORDER)
    tab.to_csv(OUT / "disorder_by_superkingdom.csv")
    say("\nDisorder by superkingdom:\n" + tab.round(3).to_string())


def fig_d2(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    pos = np.arange(len(ORDER))
    for k, (col, lab) in enumerate([("plddt_all", "all residues"), ("plddt_ordered", "ordered residues")]):
        data = [df.loc[df.superkingdom == sk, col].dropna().values for sk in ORDER]
        bp = axes[0].boxplot(data, positions=pos * 3 + k, showfliers=False, patch_artist=True, widths=0.8,
                             medianprops={"color": "black"})
        for patch, sk in zip(bp["boxes"], ORDER):
            patch.set_facecolor(COLORS[sk])
            patch.set_alpha(0.35 if k == 0 else 0.8)
    axes[0].set_xticks(pos * 3 + 0.5, ORDER, rotation=40, ha="right")
    axes[0].set_ylabel("Mean pLDDT per protein")
    axes[0].set_title("light: all residues, dark: AIUPred-ordered residues", fontsize=9)

    per = df.groupby(["proteome", "superkingdom"]).agg(
        all=("plddt_all", "median"), ordered=("plddt_ordered", "median")).reset_index()
    per.to_csv(OUT / "D2_per_proteome_medians.csv", index=False)
    for sk in ORDER:
        d = per[per.superkingdom == sk]
        axes[1].scatter(d["all"], d["ordered"], color=COLORS[sk], label=sk, s=30)
    lo, hi = per[["all", "ordered"]].min().min() - 2, per[["all", "ordered"]].max().max() + 2
    axes[1].plot([lo, hi], [lo, hi], color="grey", lw=0.8, ls="--")
    axes[1].set_xlabel("Proteome median pLDDT, all residues")
    axes[1].set_ylabel("Proteome median pLDDT, ordered residues")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "D2_all_vs_ordered_plddt")

    gap = []
    for col in ("plddt_all", "plddt_ordered", "plddt_global"):
        p = df.loc[df.is_plant == 1, col].median()
        o = df.loc[df.is_plant == 0, col].median()
        e = df.loc[df.superkingdom == "Animalia", col].median()
        gap.append({"measure": col, "plants": p, "non_plants": o, "animals": e,
                    "gap_vs_non_plants": o - p, "gap_vs_animals": e - p})
    gap = pd.DataFrame(gap)
    gap.to_csv(OUT / "plant_gap.csv", index=False)
    say("\nPlant pLDDT gap (medians):\n" + gap.round(2).to_string(index=False))


def fig_d3(df):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bins = np.linspace(0, df.log_msa.max() + 0.01, 25)
    rows = []
    for sk in ORDER:
        d = df[df.superkingdom == sk].dropna(subset=["log_msa"])
        b_all = binned(d.log_msa.values, d.plddt_all.values, bins)
        dd = d.dropna(subset=["plddt_ordered"])
        b_ord = binned(dd.log_msa.values, dd.plddt_ordered.values, bins)
        ax.plot(b_all.x, b_all["median"], color=COLORS[sk], lw=1, ls="--")
        ax.plot(b_ord.x, b_ord["median"], color=COLORS[sk], lw=2, label=sk)
        rows += [b_all.assign(superkingdom=sk, measure="all"), b_ord.assign(superkingdom=sk, measure="ordered")]
    ax.set_xlabel("log10 MSA depth (AFDB msa_depths.csv)")
    ax.set_ylabel("Median pLDDT")
    ax.set_title("solid: ordered residues only, dashed: all residues", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "D3_plddt_vs_msa_ordered")
    pd.concat(rows).to_csv(OUT / "D3_binned.csv", index=False)

    df = df.dropna(subset=["log_msa"]).copy()
    df["msa_quintile"] = pd.qcut(df.log_msa, 5, labels=False, duplicates="drop")
    strat = df.groupby(["msa_quintile", "is_plant"])[["plddt_all", "plddt_ordered"]].median().unstack()
    strat.to_csv(OUT / "plant_gap_by_msa_quintile.csv")
    say("\nMedian pLDDT by MSA-depth quintile (is_plant 0/1):\n" + strat.round(2).to_string())


def regressions(df, disorder_col="frac_disordered", label="aiupred", data_note="all proteins"):
    d = df.dropna(subset=["log_msa", "plddt_global", disorder_col]).copy()
    d["disorder"] = d[disorder_col]
    models = {
        "M1_base": "plddt_global ~ log_msa + has_template + log_len + is_plant",
        "M2_plus_disorder": "plddt_global ~ log_msa + has_template + log_len + disorder + is_plant",
        "M3_interaction": "plddt_global ~ log_msa * is_plant + has_template + log_len + disorder",
        "M4_superkingdom": "plddt_global ~ log_msa + has_template + log_len + disorder"
                           " + C(superkingdom, Treatment('Viridiplantae'))",
    }
    ordered_col = "plddt_ordered" if label == "aiupred" else "plddt_ordered_adopt"
    if ordered_col in d:
        models["M5_ordered_outcome"] = (f"{ordered_col} ~ log_msa + has_template + log_len + is_plant")
    rows = []
    for name, f in models.items():
        dd = d.dropna(subset=[ordered_col]) if "ordered" in name else d
        fit = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd.proteome.astype("category").cat.codes})
        for term in fit.params.index:
            rows.append({"disorder_source": label, "data": data_note, "model": name, "term": term,
                         "coef": fit.params[term], "se_cluster_proteome": fit.bse[term],
                         "p": fit.pvalues[term], "n": int(fit.nobs), "r2": fit.rsquared})
    res = pd.DataFrame(rows)
    key = res[res.term.isin(["is_plant", "disorder", "log_msa", "log_msa:is_plant"])]
    say(f"\nRegression ({label} disorder, {data_note}); SE clustered by proteome:\n"
        + key[["model", "term", "coef", "se_cluster_proteome", "p", "n", "r2"]].round(4).to_string(index=False))
    return res


def adopt_check(df):
    if not ADOPT.exists():
        say("\nADOPT subset not found; skipping ADOPT check")
        return None
    ad = pq.read_table(ADOPT).to_pandas()
    ids = ad.afdb_entry_id.tolist()
    t = pq.read_table(DISORDER, columns=["afdb_entry_id", "disorder_per_residue"])
    t = t.filter(pc.is_in(t.column("afdb_entry_id"), value_set=pa.array(ids)))
    iu = dict(zip(t.column(0).to_pylist(), t.column(1).to_pylist()))
    rhos, agree = [], []
    for e, z in zip(ad.afdb_entry_id, ad.adopt_z_per_residue):
        s = iu.get(e)
        if s is None or len(s) != len(z) or len(z) < 10:
            rhos.append(np.nan)
            agree.append(np.nan)
            continue
        s, z = np.asarray(s), np.asarray(z)
        r = spearmanr(s, -z).statistic if np.std(s) > 0 and np.std(z) > 0 else np.nan
        rhos.append(r)
        agree.append(float(np.mean((s > 0.5) == (z < 8))))
    ad["rho_aiupred_vs_adopt"] = rhos
    ad["residue_agreement"] = agree
    m = df.merge(ad[["afdb_entry_id", "frac_disordered_adopt", "plddt_ordered_adopt", "adopt_windowed",
                     "rho_aiupred_vs_adopt", "residue_agreement"]], on="afdb_entry_id", how="inner")
    m["adopt_minus_aiupred"] = m.frac_disordered_adopt - m.frac_disordered
    tab = m.groupby("superkingdom").agg(
        proteins=("afdb_entry_id", "size"),
        median_rho=("rho_aiupred_vs_adopt", "median"),
        median_residue_agreement=("residue_agreement", "median"),
        frac_dis_aiupred=("frac_disordered", "mean"),
        frac_dis_adopt=("frac_disordered_adopt", "mean"),
    ).reindex(ORDER)
    tab.to_csv(OUT / "adopt_vs_aiupred_by_superkingdom.csv")
    say("\nADOPT vs AIUPred (per-protein Spearman of AIUPred vs -Z; residue agreement at 0.5 / Z<8):\n"
        + tab.round(3).to_string())

    r_all = spearmanr(m.log_msa, m.adopt_minus_aiupred, nan_policy="omit").statistic
    say(f"\nConfound test: Spearman(log MSA depth, ADOPT - AIUPred disorder) = {r_all:.3f} (all subset)")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bins = np.linspace(0, m.log_msa.max() + 0.01, 13)
    rows = []
    for sk in ORDER:
        d = m[m.superkingdom == sk].dropna(subset=["log_msa"])
        if len(d) < 50:
            continue
        r = spearmanr(d.log_msa, d.adopt_minus_aiupred).statistic
        say(f"  {sk}: rho = {r:.3f} (n = {len(d)})")
        b = binned(d.log_msa.values, d.adopt_minus_aiupred.values, bins)
        ax.plot(b.x, b["median"], color=COLORS[sk], lw=2, label=sk)
        rows.append(b.assign(superkingdom=sk))
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("log10 MSA depth")
    ax.set_ylabel("ADOPT minus AIUPred fraction disordered")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "D4_adopt_minus_aiupred_vs_msa")
    if rows:
        pd.concat(rows).to_csv(OUT / "D4_binned.csv", index=False)

    res = [regressions(m, "frac_disordered", "aiupred", "ADOPT subset"),
           regressions(m, "frac_disordered_adopt", "adopt", "ADOPT subset")]
    m.drop(columns=[c for c in m.columns if c.endswith("per_residue")], errors="ignore") \
     .to_csv(OUT / "adopt_subset_merged.csv", index=False)
    return pd.concat(res)


def main():
    global OUT, V6, DISORDER, ADOPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--v6", type=Path, default=V6)
    ap.add_argument("--aiupred", type=Path, default=DISORDER)
    ap.add_argument("--adopt", type=Path, default=ADOPT)
    args = ap.parse_args()
    OUT, V6, DISORDER, ADOPT = args.out, args.v6, args.aiupred, args.adopt
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    fig_d1(df)
    fig_d2(df)
    fig_d3(df)
    reg = [regressions(df)]
    extra = adopt_check(df)
    if extra is not None:
        reg.append(extra)
    pd.concat(reg).to_csv(OUT / "regressions.csv", index=False)
    df.drop(columns=["disorder_error"]).to_parquet(OUT / "merged_per_protein.parquet", index=False)
    (OUT / "summary.txt").write_text("\n".join(summary_lines) + "\n")
    print(f"\nresults in {OUT}")


if __name__ == "__main__":
    main()
