#!/usr/bin/env python3
"""Compare the AI-selected plant proteins (sel3800) with recently solved plant PDB proteins (pdb3825) and random plant
proteins (Dataset S10).

Sets
  sel3800               the 3,800 AFDB v6 proteins selected by the novelty score against the baseline template pool
                        (one row per selected sequence)
  pdb3825 full-length   UniProt proteins behind the 3,825 plant PDB sequences first released 2021-02-03 .. 2026-09-30
                        (one row per accession; sequences without a UniProt mapping are construct-only)
  pdb3825 constructs    the solved sequences themselves (one row per PDB sequence)
  random_pool           3,800 plant proteins without a PDB chain, drawn from the candidate pool minus sel3800
  random_matched        the same, with the species mix of sel3800

Measures: disorder (AIUPred), annotation (UniProt), Pfam, family size (MMseqs2 plant homologs, ESM-2 neighbours),
distances to other plant sequences, gene age (GenEra) and length. Every comparison is repeated for the four species
shared by all sets (Arabidopsis, rice, maize, soybean). Tests: Mann-Whitney U with Cliff's delta (continuous),
Fisher's exact test (proportions). Same code as the earlier compare_sets.py, with the sel3800 inputs replaced.

Usage: python set2_compare_sets.py <campaign folder> <sel3800 ages csv> <output folder>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

CROP_TAXA = {3702: "Arabidopsis", 39947: "rice", 39946: "rice", 4530: "rice", 4577: "maize", 3847: "soybean"}
CROP_NAMES = {"Arabidopsis thaliana": "Arabidopsis", "Oryza sativa subsp. japonica": "rice",
              "Oryza sativa subsp. indica": "rice", "Oryza sativa": "rice", "Zea mays": "maize",
              "Glycine max": "soybean"}
SETS = ["sel3800", "pdb3825_full", "pdb3825_construct", "random_matched", "random_pool"]
LABEL = {"sel3800": "AI sel3800", "pdb3825_full": "PDB 2021-26 (full-length)",
         "pdb3825_construct": "PDB 2021-26 (construct)", "random_matched": "Random (sel3800 species mix)",
         "random_pool": "Random plant (no structure)"}
SHORT = {"sel3800": "AI 3800", "pdb3825_full": "PDB full", "pdb3825_construct": "PDB construct",
         "random_matched": "Random (matched)", "random_pool": "Random (all)"}
COLOR = {"sel3800": "#d95f02", "pdb3825_full": "#1b9e77", "pdb3825_construct": "#66a61e",
         "random_matched": "#7570b3", "random_pool": "#999999"}
AGE_ORDER = ["all_life", "eukaryotes", "kingdom_only", "family_or_genus"]
FAMILY_COLS = ["n_plant_homologs", "n_plant_homologs_qcov", "n_plant_homologs_id40", "n_crop4_homologs",
               "d_homolog_mean", "n_within_1.0", "n_within_1.5", "n_within_2.0", "d_nearest_plant", "d_mean_plant",
               "homolog_search_capped"]


def read(path, **kw):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"missing {path}")
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", low_memory=False, **kw)


def selection(camp, ages_path):
    fig = camp / "figures"
    dis = read(fig / "disorder_set2" / "sel3800_aiupred.tsv", dtype={"seq_id": str})
    base = dis[["seq_id", "representative_accession", "organism_scientific", "length_x", "plddt",
                "frac_disordered", "mean_disorder", "n_idr_30", "longest_idr"]].rename(
        columns={"representative_accession": "accession", "organism_scientific": "organism", "length_x": "length"})
    ann = read(fig / "annotation_set2" / "selection_set2_annotated.tsv", dtype={"seq_id": str})
    pf_ann = read(fig / "pfam_set2" / "selection_set2_pfam.tsv", dtype={"seq_id": str})
    base = base.merge(ann[["seq_id", "uncharacterized", "poorly_characterized", "has_interpro",
                           "has_function_cc", "is_reviewed", "annotation_score_num"]].drop_duplicates("seq_id"),
                      on="seq_id", how="left")
    pf = pf_ann.rename(columns={"n_unique_pfam": "pfam_unique_families", "best_name": "pfam_best_family"})
    base = base.merge(pf[["seq_id", "pfam_unique_families", "pfam_best_family", "has_duf"]].drop_duplicates("seq_id"),
                      on="seq_id", how="left")
    base["has_pfam"] = base.pfam_unique_families.fillna(0).gt(0)
    ages = read(ages_path, dtype={"db_accession": str})
    base = base.merge(ages[["db_accession", "age_bin"]].drop_duplicates("db_accession").rename(
        columns={"db_accession": "accession"}), on="accession", how="left")
    base["crop"] = base.organism.map(CROP_NAMES)
    base["set"] = "sel3800"
    base["key"] = base.seq_id
    assert len(base) == 3800 and base.seq_id.is_unique
    return base


def pdb3825(camp):
    P = camp / "pdb3825" / "results"
    t = read(P / "pdb3825_table.tsv", dtype={"accession": str, "embed_id": str})
    t["taxid"] = pd.to_numeric(t.taxid, errors="coerce")
    full = t[t.sequence_source.ne("construct")].drop_duplicates("query_id").copy()
    full = full[["query_id", "accession", "organism", "taxid", "full_len"]].rename(columns={"full_len": "length"})
    dis = read(P / "pdb3825_aiupred_fulllength.tsv")
    full = full.merge(dis[["query_id", "frac_disordered", "mean_disorder", "n_idr_30", "longest_idr"]],
                      on="query_id", how="left")
    ann = read(P / "pdb3825_uniprot_annotation.tsv", dtype={"accession": str})
    full = full.merge(ann[["accession", "uncharacterized", "poorly_characterized", "has_interpro", "has_function_cc",
                           "is_reviewed", "annotation_score_num"]].drop_duplicates("accession"), on="accession", how="left")
    con = t[["embed_id", "accession", "organism", "taxid", "construct_len", "first_release"]].rename(
        columns={"construct_len": "length"}).copy()
    con["query_id"] = "pdb_" + con.embed_id
    cdis = read(P / "pdb3825_aiupred_constructs.tsv")
    con = con.merge(cdis[["query_id", "frac_disordered", "mean_disorder", "n_idr_30", "longest_idr"]],
                    on="query_id", how="left")
    for df, name in ((full, "fulllength"), (con, "constructs")):
        pf = read(P / f"pdb3825_pfam_{name}.tsv")
        df_pf = pf.rename(columns={pf.columns[0]: "query_id"})
        df[["pfam_unique_families", "pfam_best_family", "has_duf"]] = df[["query_id"]].merge(
            df_pf, on="query_id", how="left")[["pfam_unique_families", "pfam_best_family", "has_duf"]].to_numpy()
        df["pfam_unique_families"] = pd.to_numeric(df.pfam_unique_families, errors="coerce").fillna(0)
        df["has_pfam"] = df.pfam_unique_families.gt(0)
        df["has_duf"] = df.has_duf.fillna(False).astype(bool)
    ages = read(P / "pdb3825_genera_ages.tsv")
    full = full.merge(ages[["query_id", "age_bin"]], on="query_id", how="left")
    full["crop"] = full.taxid.map(CROP_TAXA)
    con["crop"] = con.taxid.map(CROP_TAXA)
    full["set"], con["set"] = "pdb3825_full", "pdb3825_construct"
    full["key"], con["key"] = full.query_id, con.query_id
    return full, con


def add_family(df, camp):
    fm = read(camp / "set2" / "family_metrics" / "family_metrics.tsv", dtype={"query_id": str})
    fm = fm.rename(columns={"query_id": "key"})
    keep = ["set", "key"] + [c for c in FAMILY_COLS if c in fm.columns]
    out = df.merge(fm[keep], on=["set", "key"], how="left")
    extra = fm.set_index(["set", "key"]).plddt
    idx = pd.MultiIndex.from_arrays([out.set, out.key])
    out["plddt"] = out.plddt.where(out.plddt.notna(), pd.Series(extra.reindex(idx).to_numpy(), index=out.index))
    base = fm[fm.set.isin(["random_pool", "random_matched"])].copy()
    base = base[keep + [c for c in ("accession", "plddt", "organism", "length") if c in base.columns]]
    base["crop"] = base.organism.map(CROP_NAMES)
    out = pd.concat([out, base], ignore_index=True, sort=False)
    for s in ("sel3800", "pdb3825_full", "pdb3825_construct"):
        miss = out[out.set.eq(s)].n_plant_homologs.isna().sum()
        print(f"  family metrics missing for {miss} rows of {s}")
    return out


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue


CONT = [("frac_disordered", "Disordered fraction (AIUPred > 0.5)"), ("mean_disorder", "Mean AIUPred score"),
        ("longest_idr", "Longest disordered region (residues)"), ("length", "Length (residues)"),
        ("n_plant_homologs", "Plant homologs (MMseqs2, both >= 50% covered)"),
        ("n_plant_homologs_qcov", "Plant homologs (MMseqs2, query >= 50% covered)"),
        ("n_plant_homologs_id40", "Plant homologs >= 40% identity"),
        ("n_crop4_homologs", "Homologs in Arabidopsis/rice/maize/soybean"),
        ("n_within_1.5", "Plant proteins within ESM-2 distance 1.5"),
        ("d_nearest_plant", "Distance to the nearest other plant sequence"),
        ("d_mean_plant", "Mean distance to all other plant sequences"),
        ("d_homolog_mean", "Average homolog distance"),
        ("annotation_score_num", "UniProt annotation score"), ("plddt", "AFDB v6 global pLDDT")]
PROP = [("uncharacterized", "Uncharacterized (UniProt)"), ("poorly_characterized", "Poorly characterized"),
        ("has_interpro", "Has InterPro entry"), ("has_function_cc", "Has function comment"),
        ("is_reviewed", "Swiss-Prot reviewed"), ("has_pfam", "Has >= 1 Pfam domain"), ("has_duf", "Has DUF domain"),
        ("idr30", "Has disordered region >= 30 residues"),
        ("age_all_life", "Gene age: homologs across all life"),
        ("age_plant_restricted", "Gene age: plant-restricted (kingdom or family/genus)"),
        ("age_family_genus", "Gene age: family or genus only")]


def stats_table(df, subset_name):
    rows = []
    refs = [s for s in ("pdb3825_full", "pdb3825_construct", "random_matched", "random_pool") if s in set(df.set)]
    sel = "sel3800"
    for ref in refs:
        a, b = df[df.set.eq(sel)], df[df.set.eq(ref)]
        for col, label in CONT:
            if col in df and a[col].notna().sum() >= 10 and b[col].notna().sum() >= 10:
                x, y = a[col].dropna(), b[col].dropna()
                d, p = cliffs_delta(x, y)
                rows.append({"subset": subset_name, "measure": label, "AI set": sel, "reference": ref,
                             "n_AI": len(x), "n_ref": len(y), "AI median": x.median(), "ref median": y.median(),
                             "Cliff's delta (AI vs ref)": d, "p": p})
        for col, label in PROP:
            if col in df and a[col].notna().sum() >= 10 and b[col].notna().sum() >= 10:
                x, y = a[col].dropna().astype(bool), b[col].dropna().astype(bool)
                _, p = fisher_exact([[x.sum(), (~x).sum()], [y.sum(), (~y).sum()]])
                rows.append({"subset": subset_name, "measure": label, "AI set": sel, "reference": ref,
                             "n_AI": len(x), "n_ref": len(y), "AI median": 100 * x.mean(),
                             "ref median": 100 * y.mean(), "Cliff's delta (AI vs ref)": np.nan, "p": p,
                             "difference (pp)": 100 * (x.mean() - y.mean())})
    return pd.DataFrame(rows)


def plot_panels(df, tag, title, out):
    cols = [(c, l) for c, l in CONT if c in df and df[c].notna().any()][:10]
    sets = [s for s in SETS if s in set(df.set)]
    n = len(cols)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 8))
    for ax, (c, label) in zip(axes.flat, cols):
        data = [df.loc[df.set.eq(s), c].dropna().to_numpy(float) for s in sets]
        log = c.startswith("n_")
        plot_data = [np.log10(d + 1) if log else d for d in data]
        keep = [i for i, d in enumerate(plot_data) if len(d)]
        bp = ax.boxplot([plot_data[i] for i in keep], showfliers=False, patch_artist=True, widths=0.6)
        for patch, i in zip(bp["boxes"], keep):
            patch.set_facecolor(COLOR[sets[i]])
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(keep) + 1))
        ax.set_xticklabels([SHORT[sets[i]] for i in keep], fontsize=8, rotation=30, ha="right")
        ax.set_title(label + (" (log10 n+1)" if log else ""), fontsize=9, pad=14)
        for j, i in enumerate(keep):
            ax.text(j + 1, ax.get_ylim()[1], f"n={len(data[i]):,}", ha="center", va="bottom", fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / f"continuous_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(camp, ages_path, out):
    camp, out = Path(camp), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    full, con = pdb3825(camp)
    df = pd.concat([selection(camp, ages_path), full, con], ignore_index=True, sort=False)
    df = add_family(df, camp)
    df["idr30"] = pd.to_numeric(df.n_idr_30, errors="coerce").gt(0).where(df.n_idr_30.notna())
    aged = df.age_bin.isin(AGE_ORDER)
    df["age_all_life"] = df.age_bin.eq("all_life").where(aged)
    df["age_plant_restricted"] = df.age_bin.isin(["kingdom_only", "family_or_genus"]).where(aged)
    df["age_family_genus"] = df.age_bin.eq("family_or_genus").where(aged)
    for c in ("uncharacterized", "poorly_characterized", "has_interpro", "has_function_cc", "is_reviewed"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_csv(out / "per_protein_comparison.tsv", sep="\t", index=False)
    counts = df.groupby("set").agg(n=("key", "size"), crop=("crop", lambda s: s.notna().sum()))
    print(counts.to_string())
    df.groupby(["set", "crop"]).size().unstack(fill_value=0).to_csv(out / "species_composition.tsv", sep="\t")
    stats = pd.concat([stats_table(df, "all proteins"), stats_table(df[df.crop.notna()], "Arabidopsis/rice/maize/soybean")])
    stats.to_csv(out / "comparison_statistics.tsv", sep="\t", index=False)
    plot_panels(df, "all", "All proteins", out)
    pd.set_option("display.width", 250)
    show = stats[(stats["reference"] == "pdb3825_full")][["subset", "measure", "n_AI", "n_ref", "AI median",
                                                        "ref median", "Cliff's delta (AI vs ref)", "p"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main(*sys.argv[1:])
