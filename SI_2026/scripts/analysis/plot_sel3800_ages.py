#!/usr/bin/env python3
"""Same GenEra figure types as conservation/plot_sample_ages.py, for the 3800 selection.

Produces (under campaign/figures/genera_ages_3800 and analysis server mirror):
  sel3800_genera_age_mix.png      — age-bin mix (overall + by top genera)
  sel3800_genera_plddt.png        — pLDDT by age bin
  sel3800_genera_by_species.png   — per-species age stacks (like by_proteome)
  sel3800_genera_neff.png         — Neff vs pLDDT by age (if Neff available)
  sel3800_genera_ages.csv
  sel3800_genera_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/server_data/genEra/scripts")
import map_gene_ages as mga

ROOT = Path("/path/to/server_data/genEra/sel3800")
TAXDUMP = Path("/path/to/server_data/genEra/taxdump")
NEFF = Path("/path/to/server_data/neff_v6/merged_neff.parquet")
DISORDER = Path("/path/to/server_data/disorder/results/merged_per_protein.parquet")
META = Path("/path/to/server_data/conservation/query_meta.tsv")
OUT = ROOT / "figures" / "genera_ages_3800"
# also stage under campaign path if mounted via NFS — keep analysis server-local primary
OUT.mkdir(parents=True, exist_ok=True)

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


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(width=1.2, length=3, labelsize=8)


def save(fig, name: str):
    path = OUT / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=140)
    plt.close(fig)
    print("wrote", path, flush=True)


def read_ages() -> pd.DataFrame:
    frames = []
    for path in sorted((ROOT / "out").glob("*/*_gene_ages.tsv")):
        species = path.parent.name
        table = pd.read_csv(
            path,
            sep="\t",
            header=None,
            comment="#",
            names=["gene", "phylostratum", "rank", "taxonomic_representativeness"],
        )
        table = table[~table.gene.astype(str).str.startswith("#")]
        table["species"] = species
        frames.append(table)
    if not frames:
        raise SystemExit(f"no gene_ages.tsv under {ROOT}/out")
    ages = pd.concat(frames, ignore_index=True)
    ids = pd.read_csv(ROOT / "species_ids.tsv", sep="\t")
    tax = ids.groupby("species").taxid.first()
    org = ids.groupby("species").organism.first()
    ages["query_taxid"] = ages.species.map(tax).astype(int)
    ages["organism"] = ages.species.map(org)
    ages["genus"] = ages.organism.fillna("").astype(str).str.split().str[0]
    return ages


def classify(ages, parent, rank, names):
    labels, taxids = [], []
    for stratum, score, taxid in zip(
        ages.phylostratum, ages.taxonomic_representativeness, ages.query_taxid
    ):
        label, age_taxid = mga.classify(
            stratum, score, int(taxid), parent, rank, names
        )
        labels.append(label)
        taxids.append(age_taxid)
    ages = ages.copy()
    ages["age_bin"] = labels
    ages["age_taxid"] = taxids
    return ages


def attach(ages: pd.DataFrame) -> pd.DataFrame:
    merged = ages.rename(columns={"gene": "db_accession"}).copy()
    # pLDDT from query_meta if available
    try:
        meta = pd.read_csv(
            META,
            sep="\t",
            usecols=["db_accession", "plddt_global", "organism_scientific", "tax_group7"],
        )
        meta["db_accession"] = meta.db_accession.astype(str)
        merged["db_accession"] = merged.db_accession.astype(str)
        merged = merged.merge(meta, on="db_accession", how="left", suffixes=("", "_meta"))
        if "organism_scientific" in merged.columns:
            merged["organism"] = merged.organism.fillna(merged.organism_scientific)
    except Exception as exc:
        print("meta join skipped", exc, flush=True)
        merged["plddt_global"] = np.nan
        merged["tax_group7"] = "Viridiplantae"

    # fallback pLDDT from selection TSV if present on analysis server
    sel_path = ROOT / "selected_sequences.tsv"
    if sel_path.exists() and merged.plddt_global.isna().mean() > 0.5:
        sel = pd.read_csv(sel_path, sep="\t")
        acc = sel.get("representative_accession", sel.get("db_accession"))
        plddt = sel.get("plddt", sel.get("plddt_global"))
        if acc is not None and plddt is not None:
            tmp = pd.DataFrame(
                {"db_accession": acc.astype(str), "plddt_sel": pd.to_numeric(plddt, errors="coerce")}
            ).drop_duplicates("db_accession")
            merged = merged.merge(tmp, on="db_accession", how="left")
            merged["plddt_global"] = merged.plddt_global.fillna(merged.plddt_sel)

    try:
        neff = pd.read_parquet(NEFF, columns=["db_accession", "neff"]).drop_duplicates(
            "db_accession"
        )
        neff["db_accession"] = neff.db_accession.astype(str)
        merged = merged.merge(neff, on="db_accession", how="left")
    except Exception as exc:
        print("neff join skipped", exc, flush=True)
        merged["neff"] = np.nan

    try:
        disorder = pd.read_parquet(
            DISORDER, columns=["db_accession", "frac_disordered"]
        ).drop_duplicates("db_accession")
        disorder["db_accession"] = disorder.db_accession.astype(str)
        merged = merged.merge(disorder, on="db_accession", how="left")
    except Exception as exc:
        print("disorder join skipped", exc, flush=True)
        merged["frac_disordered"] = np.nan

    if "tax_group7" not in merged.columns or merged.tax_group7.isna().all():
        merged["tax_group7"] = "Viridiplantae"
    return merged


def plot_mix(df: pd.DataFrame):
    """Overall age mix + top genera (plant-only analogue of kingdom mix)."""
    counted = df[df.age_bin.isin(BINS)]
    top_genera = (
        counted.genus.value_counts().head(8).index.tolist()
        if counted.genus.notna().any()
        else []
    )
    panels = ["All 3800"] + top_genera
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(panels))
    bottom = np.zeros(len(panels))
    for b in BINS:
        heights = []
        for panel in panels:
            if panel == "All 3800":
                sub = counted
            else:
                sub = counted[counted.genus.eq(panel)]
            heights.append(float((sub.age_bin.eq(b)).mean()) if len(sub) else 0.0)
        ax.bar(x, heights, bottom=bottom, color=BIN_COLOR[b], width=0.72, label=BIN_LABEL[b])
        bottom += np.asarray(heights)
    labels = []
    for panel in panels:
        sub = counted if panel == "All 3800" else counted[counted.genus.eq(panel)]
        labels.append(f"{panel}\nn={len(sub)}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of proteins")
    ax.set_title("GenEra age of the 3,800 selected plant proteins")
    style(ax)
    ax.legend(
        frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18)
    )
    fig.tight_layout()
    save(fig, "sel3800_genera_age_mix")


def plot_plddt(df: pd.DataFrame):
    counted = df[df.age_bin.isin(BINS) & df.plddt_global.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)

    # overall
    ax = axes[0]
    data, positions, colors = [], [], []
    for i, b in enumerate(BINS):
        values = counted.loc[counted.age_bin.eq(b), "plddt_global"]
        if len(values) < 8:
            continue
        data.append(values.to_numpy())
        positions.append(i)
        colors.append(BIN_COLOR[b])
    if data:
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.62,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 0.8},
            boxprops={"linewidth": 0.4},
            whiskerprops={"linewidth": 0.6},
            capprops={"linewidth": 0.6},
        )
        for box, color in zip(bp["boxes"], colors):
            box.set_facecolor(color)
            box.set_alpha(0.9)
    ax.set_title(f"All selected\nn={len(counted)}", fontsize=10)
    ax.set_xticks(range(len(BINS)))
    ax.set_xticklabels([BIN_LABEL[b] for b in BINS], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(20, 100)
    ax.set_ylabel("Global pLDDT")
    style(ax)

    # top genera facet as grouped boxes is crowded — show top-4 genera medians as points
    ax = axes[1]
    top = counted.genus.value_counts().head(4).index.tolist()
    for j, genus in enumerate(top):
        sub = counted[counted.genus.eq(genus)]
        for i, b in enumerate(BINS):
            vals = sub.loc[sub.age_bin.eq(b), "plddt_global"]
            if len(vals) < 5:
                continue
            ax.scatter(
                [i + (j - 1.5) * 0.18],
                [vals.median()],
                s=55,
                color=BIN_COLOR[b],
                zorder=3,
            )
            ax.vlines(
                i + (j - 1.5) * 0.18,
                vals.quantile(0.25),
                vals.quantile(0.75),
                color=BIN_COLOR[b],
                lw=2,
                alpha=0.7,
            )
        ax.scatter([], [], s=55, color="#333333", label=genus)
    ax.set_xticks(range(len(BINS)))
    ax.set_xticklabels([BIN_LABEL[b] for b in BINS], rotation=25, ha="right", fontsize=8)
    ax.set_title("Top genera (median ± IQR)", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    style(ax)

    fig.suptitle(
        "AlphaFold confidence by GenEra age (3800 selection). Boxes need ≥8 proteins.",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "sel3800_genera_plddt")


def short_organism(text: str, species: str) -> str:
    words = str(text).replace("(", " ").split()
    if len(words) >= 2 and words[0][:1].isalpha():
        return f"{words[0][0]}. {words[1]}"
    return species.split("_")[0]


def plot_by_species(df: pd.DataFrame):
    counted = df[df.age_bin.isin(BINS)]
    # keep species with enough proteins
    counts = counted.species.value_counts()
    order_sp = counts[counts >= 5].index.tolist()
    # order by all_life share
    scored = []
    for sp in order_sp:
        piece = counted[counted.species.eq(sp)]
        scored.append((float((piece.age_bin.eq("all_life")).mean()), sp))
    order_sp = [sp for _, sp in sorted(scored, reverse=True)]
    # cap for readability
    order_sp = order_sp[:40]

    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    x = np.arange(len(order_sp))
    bottom = np.zeros(len(order_sp))
    for b in BINS:
        heights = [
            float((counted[counted.species.eq(sp)].age_bin.eq(b)).mean()) for sp in order_sp
        ]
        ax.bar(x, heights, bottom=bottom, color=BIN_COLOR[b], width=0.78, label=BIN_LABEL[b])
        bottom += np.asarray(heights)
    labels = []
    for sp in order_sp:
        name = counted.loc[counted.species.eq(sp), "organism"].dropna()
        lab = short_organism(name.iloc[0], sp) if len(name) else sp
        n = int(counts.get(sp, 0))
        labels.append(f"{lab} ({n})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=55, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction")
    ax.set_title(
        "Each bar is one species in the 3800 set (n≥5), ordered by share assigned to all life."
    )
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    fig.tight_layout()
    save(fig, "sel3800_genera_by_species")


def plot_neff(df: pd.DataFrame):
    use = df[df.age_bin.isin(BINS) & df.neff.notna() & df.plddt_global.notna()].copy()
    if len(use) < 50:
        print("neff figure skipped", len(use), flush=True)
        return
    use["log10_neff"] = np.log10(use.neff.clip(lower=0) + 1)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for b in BINS:
        piece = use[use.age_bin.eq(b)]
        if len(piece) < 8:
            continue
        ax.scatter(
            piece.log10_neff,
            piece.plddt_global,
            s=18,
            alpha=0.7,
            c=BIN_COLOR[b],
            linewidths=0,
            label=f"{BIN_LABEL[b]} (n={len(piece)})",
        )
    ax.set_xlabel("log10(Neff + 1)")
    ax.set_ylabel("Global pLDDT")
    ax.set_ylim(20, 100)
    ax.set_title("3800 selection: GenEra age with Neff")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "sel3800_genera_neff")


def main():
    if not (ROOT / "SEL3800_DONE").exists():
        n_done = len(list((ROOT / "out").glob("*.done")))
        print(f"WARN: SEL3800_DONE missing ({n_done} species .done); plotting whatever ages exist")
    parent, rank, names = mga.load_taxdump(TAXDUMP)
    ages = classify(read_ages(), parent, rank, names)
    df = attach(ages)
    print(
        "rows",
        len(df),
        "plddt",
        int(df.plddt_global.notna().sum()),
        "neff",
        int(df.neff.notna().sum()),
        flush=True,
    )
    print(df.age_bin.value_counts(dropna=False).to_string(), flush=True)

    keep = [
        "species",
        "genus",
        "db_accession",
        "organism",
        "tax_group7",
        "phylostratum",
        "rank",
        "taxonomic_representativeness",
        "age_bin",
        "plddt_global",
        "neff",
        "frac_disordered",
    ]
    keep = [c for c in keep if c in df.columns]
    df[keep].to_csv(OUT / "sel3800_genera_ages.csv", index=False)

    counted = df[df.age_bin.isin(BINS)]
    rows = []
    for scope, sub in [("all", counted)] + [
        (g, counted[counted.genus.eq(g)]) for g in counted.genus.value_counts().head(10).index
    ]:
        if sub.empty:
            continue
        for b in BINS:
            s = sub[sub.age_bin.eq(b)]
            rows.append(
                {
                    "scope": scope,
                    "bin": b,
                    "n": int(len(s)),
                    "fraction": round(len(s) / len(sub), 4),
                    "plddt_median": round(float(s.plddt_global.median()), 2)
                    if s.plddt_global.notna().any()
                    else None,
                    "neff_median": round(float(s.neff.median()), 1)
                    if s.neff.notna().any()
                    else None,
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "sel3800_genera_summary.csv", index=False)

    plot_mix(df)
    plot_plddt(df)
    plot_by_species(df)
    plot_neff(df)
    (OUT / "PLOT_SEL3800_AGES_DONE").write_text("ok\n")
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
