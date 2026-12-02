#!/usr/bin/env python3
"""Figures for the 50-protein-per-proteome GenEra sample.

Age bins use the same rules as map_gene_ages.py. A row with a
taxonomic-representativeness score at or below 30, or a contamination flag,
stays out of the bins.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/server_data/genEra/scripts")
import map_gene_ages as mga

SAMPLE = Path("/path/to/server_data/genEra/sample")
META = Path("/path/to/server_data/conservation/query_meta.tsv")
NEFF = Path("/path/to/server_data/neff_v6/merged_neff.parquet")
DISORDER = Path("/path/to/server_data/disorder/results/merged_per_protein.parquet")
OUT = Path("/path/to/server_data/conservation/figures")
TAXDUMP = Path("/path/to/server_data/genEra/taxdump")

BINS = ["all_life", "eukaryotes", "kingdom_only", "family_or_genus"]
BIN_LABEL = {
    "all_life": "All life",
    "eukaryotes": "Eukaryotes",
    "kingdom_only": "Kingdom",
    "family_or_genus": "Family or genus",
}
BIN_COLOR = {
    "all_life": "#1b4f72",
    "eukaryotes": "#2e86ab",
    "kingdom_only": "#7f8c8d",
    "family_or_genus": "#f5b041",
}
GROUP_ORDER = [
    "Viridiplantae", "Animalia", "Parasitic Worms", "Fungi",
    "Protist", "Bacteria", "Archaea",
]
GROUP_LABEL = {
    "Viridiplantae": "Plants",
    "Animalia": "Animals",
    "Parasitic Worms": "Parasitic worms",
    "Fungi": "Fungi",
    "Protist": "Protists",
    "Bacteria": "Bacteria",
    "Archaea": "Archaea",
}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(width=1.2, length=3, labelsize=8)


def read_ages():
    frames = []
    for path in sorted(SAMPLE.joinpath("out").glob("*/*_gene_ages.tsv")):
        proteome = path.parent.name
        table = pd.read_csv(
            path, sep="\t", header=None, comment="#",
            names=["gene", "phylostratum", "rank", "taxonomic_representativeness"],
        )
        table = table[table.gene.astype(str).str.startswith("#") == False]
        table["proteome"] = proteome
        frames.append(table)
    ages = pd.concat(frames, ignore_index=True)
    ids = pd.read_csv(SAMPLE / "sample_ids.tsv", sep="\t")
    tax = ids.groupby("proteome").taxid.first()
    ages["query_taxid"] = ages.proteome.map(tax).astype(int)
    return ages


def classify(ages, parent, rank, names):
    labels, taxids = [], []
    for stratum, score, taxid in zip(
        ages.phylostratum, ages.taxonomic_representativeness, ages.query_taxid
    ):
        label, age_taxid = mga.classify(stratum, score, int(taxid), parent, rank, names)
        labels.append(label)
        taxids.append(age_taxid)
    ages = ages.copy()
    ages["age_bin"] = labels
    ages["age_taxid"] = taxids
    return ages


def attach(ages):
    meta = pd.read_csv(
        META, sep="\t",
        usecols=["db_accession", "proteome", "tax_group7", "plddt_global", "organism_scientific"],
    )
    merged = ages.merge(
        meta, left_on=["gene", "proteome"], right_on=["db_accession", "proteome"], how="left",
    )
    try:
        neff = pd.read_parquet(NEFF, columns=["db_accession", "neff"]).drop_duplicates("db_accession")
        merged = merged.merge(neff, on="db_accession", how="left")
    except Exception as exc:
        print("neff join skipped", exc, flush=True)
        merged["neff"] = np.nan
    try:
        disorder = pd.read_parquet(DISORDER, columns=["db_accession", "frac_disordered"]).drop_duplicates("db_accession")
        merged = merged.merge(disorder, on="db_accession", how="left")
    except Exception as exc:
        print("disorder join skipped", exc, flush=True)
        merged["frac_disordered"] = np.nan
    return merged


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, flush=True)


def plot_mix(df):
    groups = [g for g in GROUP_ORDER if (df.tax_group7 == g).any()]
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=140)
    x = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    plotted = df[df.age_bin.isin(BINS)]
    for b in BINS:
        heights = []
        for group in groups:
            sub = plotted[plotted.tax_group7.eq(group)]
            heights.append((sub.age_bin.eq(b)).mean() if len(sub) else 0.0)
        ax.bar(x, heights, bottom=bottom, color=BIN_COLOR[b], width=0.72, label=BIN_LABEL[b])
        bottom += np.array(heights)
    labels = []
    for group in groups:
        n_prot = plotted.loc[plotted.tax_group7.eq(group), "proteome"].nunique()
        n = int((df.tax_group7.eq(group) & df.age_bin.isin(BINS)).sum())
        labels.append(f"{GROUP_LABEL[group]}\n{n_prot} proteomes\nn={n}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of sampled proteins")
    ax.set_title("GenEra age of the 50-protein sample")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    save(fig, "sample_genera_age_mix")


def plot_plddt(df):
    groups = [g for g in GROUP_ORDER if (df.tax_group7 == g).any()]
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 6.4), dpi=140, sharey=True)
    for ax, group in zip(axes.ravel(), groups):
        sub = df[df.tax_group7.eq(group) & df.age_bin.isin(BINS)]
        data, positions, colors = [], [], []
        for i, b in enumerate(BINS):
            values = sub.loc[sub.age_bin.eq(b), "plddt_global"].dropna()
            if len(values) < 8:
                continue
            data.append(values.to_numpy())
            positions.append(i)
            colors.append(BIN_COLOR[b])
        if data:
            bp = ax.boxplot(
                data, positions=positions, widths=0.62, showfliers=False, patch_artist=True,
                medianprops={"color": "black", "linewidth": 0.8},
                boxprops={"linewidth": 0.4}, whiskerprops={"linewidth": 0.6}, capprops={"linewidth": 0.6},
            )
            for box, color in zip(bp["boxes"], colors):
                box.set_facecolor(color)
                box.set_alpha(0.9)
        n = int(sub.plddt_global.notna().sum())
        n_prot = sub.proteome.nunique()
        ax.set_title(f"{GROUP_LABEL[group]}\n{n_prot} proteomes, n={n}", fontsize=9)
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels([BIN_LABEL[b] for b in BINS], rotation=30, ha="right", fontsize=7)
        ax.set_ylim(20, 100)
        style(ax)
    for ax in axes.ravel()[len(groups):]:
        ax.set_axis_off()
    for ax in axes[:, 0]:
        ax.set_ylabel("Global pLDDT")
    fig.suptitle("AlphaFold confidence by GenEra age. Boxes need at least 8 proteins.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "sample_genera_plddt")


def short_organism(text, proteome):
    words = str(text).replace("(", " ").split()
    if len(words) >= 2 and words[0][:1].isalpha():
        return f"{words[0][0]}. {words[1]}"
    return proteome


def plot_proteomes(df):
    groups = [g for g in GROUP_ORDER if (df.tax_group7 == g).any()]
    fig, axes = plt.subplots(len(groups), 1, figsize=(12.8, 13.2), dpi=140, sharex=False)
    if len(groups) == 1:
        axes = [axes]
    for ax, group in zip(axes, groups):
        sub = df[df.tax_group7.eq(group) & df.age_bin.isin(BINS)]
        order = []
        for proteome, piece in sub.groupby("proteome"):
            order.append((float((piece.age_bin.eq("all_life")).mean()), proteome))
        order = [proteome for _share, proteome in sorted(order, reverse=True)]
        x = np.arange(len(order))
        bottom = np.zeros(len(order))
        for b in BINS:
            heights = [(sub[sub.proteome.eq(p)].age_bin.eq(b)).mean() for p in order]
            ax.bar(x, heights, bottom=bottom, color=BIN_COLOR[b], width=0.78)
            bottom += np.array(heights)
        labels = []
        for proteome in order:
            name = sub.loc[sub.proteome.eq(proteome), "organism_scientific"].dropna()
            labels.append(short_organism(name.iloc[0], proteome) if len(name) else proteome)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, rotation=40, ha="right")
        ax.set_xlim(-0.6, max(len(order) - 0.4, 1))
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fraction", fontsize=8)
        ax.set_title(GROUP_LABEL[group], fontsize=10, loc="left")
        style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BIN_COLOR[b], label=BIN_LABEL[b]) for b in BINS]
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Each bar is one proteome's 50-protein sample, ordered by the share assigned to all life.", fontsize=12, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "sample_genera_by_proteome")


def plot_neff(df):
    if df.neff.notna().sum() < 50:
        print("neff figure skipped", int(df.neff.notna().sum()), flush=True)
        return
    use = df[df.age_bin.isin(BINS) & df.neff.notna() & df.plddt_global.notna()].copy()
    use["log10_neff"] = np.log10(use.neff.clip(lower=0) + 1)
    groups = [g for g in GROUP_ORDER if (use.tax_group7 == g).sum() >= 20]
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 6.6), dpi=140, sharex=True, sharey=True)
    for ax, group in zip(axes.ravel(), groups):
        sub = use[use.tax_group7.eq(group)]
        for b in BINS:
            piece = sub[sub.age_bin.eq(b)]
            if len(piece) < 8:
                continue
            ax.scatter(
                piece.log10_neff, piece.plddt_global,
                s=16, alpha=0.75, c=BIN_COLOR[b], linewidths=0, label=BIN_LABEL[b],
            )
        ax.set_title(f"{GROUP_LABEL[group]} n={len(sub)}", fontsize=9)
        ax.set_ylim(20, 100)
        style(ax)
    for ax in axes.ravel()[len(groups):]:
        ax.set_axis_off()
    for ax in axes[-1, :]:
        ax.set_xlabel("log10(Neff + 1)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Global pLDDT")
    handles = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=BIN_COLOR[b], label=BIN_LABEL[b], markersize=6) for b in BINS]
    axes[0, 0].legend(handles=handles, frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Sampled proteins with both a GenEra age and a Neff.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "sample_genera_neff")


def main():
    parent, rank, names = mga.load_taxdump(TAXDUMP)
    ages = classify(read_ages(), parent, rank, names)
    df = attach(ages)
    print("rows", len(df), "plddt", int(df.plddt_global.notna().sum()), "neff", int(df.neff.notna().sum()), flush=True)
    print(df.age_bin.value_counts(dropna=False).to_string(), flush=True)
    print(pd.crosstab(df.tax_group7.fillna("NA"), df.age_bin).to_string(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    keep = [
        "proteome", "gene", "organism_scientific", "tax_group7", "phylostratum", "rank",
        "taxonomic_representativeness", "age_bin", "plddt_global", "neff", "frac_disordered",
    ]
    df[keep].to_csv(OUT / "sample_genera_ages.csv", index=False)
    counted = df[df.age_bin.isin(BINS)]
    rows = []
    for group in GROUP_ORDER:
        gsub = counted[counted.tax_group7.eq(group)]
        if gsub.empty:
            continue
        for b in BINS:
            s = gsub[gsub.age_bin.eq(b)]
            rows.append({
                "group": group,
                "bin": b,
                "n": int(len(s)),
                "fraction": round(len(s) / len(gsub), 4),
                "plddt_median": round(float(s.plddt_global.median()), 2) if s.plddt_global.notna().any() else None,
                "neff_median": round(float(s.neff.median()), 1) if s.neff.notna().any() else None,
            })
    pd.DataFrame(rows).to_csv(OUT / "sample_genera_summary.csv", index=False)
    plot_mix(df)
    plot_plddt(df)
    plot_proteomes(df)
    plot_neff(df)


if __name__ == "__main__":
    main()
