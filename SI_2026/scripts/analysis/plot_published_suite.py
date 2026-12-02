#!/usr/bin/env python3
"""Plots from every published phylomap that can be joined to the v6 proteomes.

Yeast GenEra IDs are SGD systematic names. They are linked through the SGD
dbxref table (systematic name -> UniProtKB accession). Older maps are linked
by TAIR locus, Ensembl gene id, UniProt accession, or HGNC symbol.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, "/path/to/server_data/conservation/scripts")
import map_gene_ages as mga

MAPS = Path("/path/to/server_data/conservation/phylomaps")
IDMAP = MAPS / "idmap"
META_PATH = Path("/path/to/server_data/conservation/query_meta.tsv")
NEFF_PATH = Path("/path/to/server_data/neff_v6/merged_neff.parquet")
DISORDER_PATH = Path("/path/to/server_data/disorder/results/merged_per_protein.parquet")
PANEL_PATH = Path("/path/to/server_data/conservation/panel_strata.parquet")
LDDT_PATH = Path("/path/to/server_data/sifts_accuracy/lddt/lddt_primary.tsv")
OUT = Path("/path/to/server_data/conservation/figures")
TAXDUMP = Path("/path/to/server_data/genEra/taxdump")

FILES = {
    "plants": MAPS / "BarreraRedondo_2023_plants.xlsx",
    "animals": MAPS / "BarreraRedondo_2023_animals.xlsx",
    "fungi": MAPS / "BarreraRedondo_2023_fungi.xlsx",
}
BARRERA = [
    ("ARATH", "plants", "3702", 3702, "Arabidopsis", "Viridiplantae"),
    ("ORYSJ", "plants", "39947", 39947, "Rice", "Viridiplantae"),
    ("SOYBN", "plants", "3847", 3847, "Soybean", "Viridiplantae"),
    ("MOUSE", "animals", "10090", 10090, "Mouse", "Animalia"),
    ("DROME", "animals", "7227", 7227, "Fruit fly", "Animalia"),
    ("CAEEL", "animals", "6239", 6239, "C. elegans", "Animalia"),
    ("YEAST", "fungi", "559292", 559292, "Budding yeast", "Fungi"),
    ("SCHPO", "fungi", "4896", 284812, "Fission yeast", "Fungi"),
]
BINS = ["all_life", "eukaryotes", "kingdom_only", "family", "species"]
BIN_LABEL = {
    "all_life": "All life",
    "eukaryotes": "Eukaryotes",
    "kingdom_only": "Kingdom",
    "family": "Family or genus",
    "species": "Species",
}
BIN_COLOR = {
    "all_life": "#1b4f72",
    "eukaryotes": "#2e86ab",
    "kingdom_only": "#7f8c8d",
    "family": "#f5b041",
    "species": "#922b21",
}
PANEL_BINS = ["universal", "eukaryote_wide", "kingdom_only", "family_or_genus", "species_only"]
PANEL_LABEL = {
    "universal": "All life",
    "eukaryote_wide": "Eukaryotes",
    "kingdom_only": "Kingdom",
    "family_or_genus": "Family",
    "species_only": "Species",
}
SPECIES_COLOR = {
    "ARATH": "#0eb519", "ORYSJ": "#196f3d", "SOYBN": "#7dcea0",
    "MOUSE": "#E41E26", "DROME": "#1a5276", "CAEEL": "#8c564b",
    "YEAST": "#F68A21", "SCHPO": "#b9770e", "HUMAN": "#6c3483", "DANRE": "#5d6d7e",
}
SPECIES_LEVEL = {"species", "subspecies", "varietas", "forma", "strain"}
FAMILY_LEVEL = {"genus", "subgenus", "family", "subfamily", "tribe", "subtribe"}
ACC_RE = r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$"


def accession(gene):
    text = str(gene).strip()
    if text.lower() in {"nan", "none", ""}:
        return ""
    if "|" in text:
        parts = [part for part in text.split("|") if part]
        if parts and parts[0] in {"sp", "tr"} and len(parts) >= 2:
            text = parts[1]
        elif len(parts) >= 2:
            text = parts[1]
        else:
            text = parts[0]
    text = text.split()[0]
    if "-" in text:
        head, tail = text.rsplit("-", 1)
        if tail.isdigit():
            text = head
    return text


def is_accession(text):
    return pd.notna(text) and re.fullmatch(ACC_RE, str(text)) is not None


def refine(bin_name, age_taxid, rank):
    if age_taxid is None or pd.isna(age_taxid):
        return bin_name
    level = rank.get(int(age_taxid), "")
    if level in SPECIES_LEVEL or str(level).startswith("species"):
        return "species"
    if level in FAMILY_LEVEL:
        return "family"
    return bin_name


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(width=1.2, length=3, labelsize=8)


def assign_names(df, parent, rank, names):
    assigned = []
    for stratum, score, taxid in zip(df.phylostratum, df.taxonomic_representativeness, df.query_taxid):
        if pd.isna(stratum) or str(stratum).strip() == "":
            assigned.append(("unmapped_stratum", None))
            continue
        use_score = 100 if pd.isna(score) else score
        assigned.append(mga.classify(stratum, use_score, int(taxid), parent, rank, names))
    df = df.copy()
    df["age_bin_lumped"] = [item[0] for item in assigned]
    df["age_taxid"] = [item[1] for item in assigned]
    df["age_bin"] = [refine(name, taxid, rank) for name, taxid in zip(df.age_bin_lumped, df.age_taxid)]
    return df


def assign_taxids(df, parent, rank):
    bins, taxids = [], []
    for age_taxid, query_taxid in zip(df.age_taxid_raw, df.query_taxid):
        try:
            age_taxid = int(age_taxid)
        except (TypeError, ValueError):
            bins.append("unmapped_stratum")
            taxids.append(None)
            continue
        bins.append(refine(mga.age_bin(age_taxid, int(query_taxid), parent, rank), age_taxid, rank))
        taxids.append(age_taxid)
    df = df.copy()
    df["age_bin"] = bins
    df["age_taxid"] = taxids
    return df


def load_sgd():
    xref = pd.read_csv(
        MAPS / "sgd_dbxref.tab", sep="\t", header=None,
        names=["acc", "db", "dbtype", "systematic", "sgdid", "standard"],
        dtype=str,
    )
    xref = xref[xref.db.eq("UniProtKB")].dropna(subset=["systematic", "acc"])
    grouped = xref.groupby("systematic")["acc"].apply(lambda values: sorted(set(values)))
    print("SGD UniProtKB systematic names", len(grouped), "rows", len(xref), flush=True)
    print("YAL001C", grouped.get("YAL001C"), flush=True)
    return grouped


def load_meta():
    meta = pd.read_csv(META_PATH, sep="\t", dtype={"db_accession": str, "ncbi_taxonomy_id": str})
    meta["db_accession"] = meta["db_accession"].astype(str)
    neff = pd.read_parquet(NEFF_PATH, columns=["db_accession", "neff"]).drop_duplicates("db_accession")
    neff["db_accession"] = neff["db_accession"].astype(str)
    disorder = pd.read_parquet(DISORDER_PATH, columns=["db_accession", "frac_disordered"]).drop_duplicates("db_accession")
    disorder["db_accession"] = disorder["db_accession"].astype(str)
    panel = pd.read_parquet(PANEL_PATH, columns=["db_accession", "panel_bin"])
    panel["db_accession"] = panel["db_accession"].astype(str)
    panel = panel.drop_duplicates("db_accession")
    lddt = pd.read_csv(
        LDDT_PATH, sep="\t",
        usecols=["db_accession", "status", "n_lddt", "lddt_ca"],
        dtype={"db_accession": str},
    )
    lddt = lddt[lddt.status.eq("ok")].sort_values("n_lddt", ascending=False)
    lddt = lddt.drop_duplicates("db_accession")[["db_accession", "lddt_ca"]]
    meta = meta.merge(neff, on="db_accession", how="left")
    meta = meta.merge(disorder, on="db_accession", how="left")
    meta = meta.merge(panel, on="db_accession", how="left")
    meta = meta.merge(lddt, on="db_accession", how="left")
    return meta


def barrera_genes(sgd):
    frames = []
    for proteome, kind, sheet_id, taxid, label, group in BARRERA:
        table = pd.read_excel(FILES[kind], sheet_name=f"{sheet_id}_gene_ages")
        table = table.rename(columns={"#gene": "gene"})
        table["proteome"] = proteome
        table["species_label"] = label
        table["plot_group"] = group
        table["source"] = "Barrera-Redondo 2023"
        table["query_taxid"] = taxid
        if proteome == "YEAST":
            table["systematic"] = table["gene"].astype(str).str.strip()
            table["acc_list"] = table["systematic"].map(sgd)
            table = table.explode("acc_list").rename(columns={"acc_list": "acc"})
            table = table.dropna(subset=["acc"])
        else:
            table["acc"] = table["gene"].map(accession)
        frames.append(table)
        print(proteome, "map links", len(table), flush=True)
    return pd.concat(frames, ignore_index=True)


def join_meta(ages, meta, proteome):
    sub = meta[meta.proteome.eq(proteome)]
    hit = ages.merge(sub, left_on="acc", right_on="db_accession", how="inner", suffixes=("", "_v6"))
    return hit


def load_human():
    table = pd.read_csv(MAPS / "Homo_sapiens.PhyloMap.csv")
    table = table.rename(columns={"Phylostratum": "rank", "GeneID": "gene"})
    table = table[table["rank"].notna()].copy()
    table["rank"] = table["rank"].astype(int)
    table["acc"] = table["gene"].map(accession)
    table["phylostratum"] = ""
    table["taxonomic_representativeness"] = np.nan
    table["proteome"] = "HUMAN"
    table["species_label"] = "Human"
    table["plot_group"] = "Human"
    table["source"] = "Lotharukpong 2023"
    table["query_taxid"] = 9606
    table["age_bin"] = "numeric"
    return table


def load_idmap(path):
    if not path.exists():
        print("missing", path, flush=True)
        return pd.DataFrame(columns=["acc", "idtype", "ext"])
    df = pd.read_csv(path, sep="\t", header=None, names=["acc", "idtype", "ext"], dtype=str)
    return df.dropna()


def locus_key(value):
    text = str(value).strip()
    if "." in text:
        head, tail = text.rsplit(".", 1)
        if tail.isdigit():
            return head
    return text


def load_older(meta, parent, rank):
    frames = []
    # Quint 2012, TAIR locus -> UniProt
    tair = load_idmap(IDMAP / "arath_idmapping.tsv")
    tair = tair[tair.idtype.isin(["Gene_OrderedLocusName", "TAIR"])].copy()
    tair["locus"] = tair["ext"].map(locus_key)
    tair = tair.drop_duplicates(["acc", "locus"])
    quint = pd.read_excel(MAPS / "Quint_2012_arabidopsis.xls", sheet_name=0)
    quint = quint.rename(columns={"Phylostratum": "rank", "Gene": "gene"})
    quint = quint.dropna(subset=["gene", "rank"])
    quint["locus"] = quint["gene"].map(locus_key)
    quint = quint.drop_duplicates("locus")
    linked = quint.merge(tair, on="locus", how="inner")
    linked["phylostratum"] = linked["rank"].astype(str)
    linked["source"] = "Quint 2012"
    linked["proteome"] = "ARATH"
    linked["species_label"] = "Arabidopsis"
    linked["query_taxid"] = 3702
    linked["age_bin"] = "numeric"
    hit = join_meta(linked, meta, "ARATH")
    # one protein keeps the oldest rank if several loci hit it
    hit = hit.sort_values("rank").drop_duplicates("db_accession")
    frames.append(hit)
    print("Quint matched", len(hit), "of map", quint.locus.nunique(), flush=True)

    ensembl = load_idmap(IDMAP / "ensembl_idmapping.tsv")
    ensembl = ensembl[ensembl.idtype.eq("Ensembl")].copy()
    ensembl["ext"] = ensembl["ext"].str.replace(r"\.\d+$", "", regex=True)
    ensembl = ensembl[ensembl.ext.str.match(r"^ENS[A-Z]*G\d+$", na=False)].copy()
    ensembl = ensembl.drop_duplicates(["acc", "ext"])
    neme_specs = [
        ("Mouse-Ens66", "MOUSE", "Mouse", 10090),
        ("Human-Ens68", "HUMAN", "Human", 9606),
        ("Zebrafish-Ens68", "DANRE", "Zebrafish", 7955),
    ]
    neme_xl = pd.ExcelFile(MAPS / "Neme_2013_phylomaps.xlsx")
    for sheet, proteome, label, taxid in neme_specs:
        table = pd.read_excel(neme_xl, sheet_name=sheet)
        table = table.rename(columns={
            "Ensembl Gene ID": "ext",
            "Oldest Phylostratum": "rank",
            "TaxID": "age_taxid_raw",
        })
        table = table.dropna(subset=["ext", "rank"])
        linked = table.merge(ensembl, on="ext", how="inner")
        linked["source"] = "Neme 2013"
        linked["proteome"] = proteome
        linked["species_label"] = label
        linked["query_taxid"] = taxid
        linked["phylostratum"] = linked["Description"].astype(str) if "Description" in linked.columns else ""
        hit = join_meta(linked, meta, proteome)
        hit = assign_taxids(hit, parent, rank)
        hit = hit.sort_values("rank").drop_duplicates("db_accession")
        frames.append(hit)
        print("Neme", proteome, "matched", len(hit), flush=True)

    symbols = load_idmap(IDMAP / "human_gene_idmapping.tsv")
    symbols = symbols[symbols.idtype.eq("Gene_Name")].copy()
    symbols["symbol"] = symbols["ext"].str.upper()
    symbols = symbols.drop_duplicates(["acc", "symbol"])
    dom = pd.read_excel(MAPS / "DomazetLoso_2010_human.xls", sheet_name="hsCancerFinalGeneTablePhylostra")
    dom = dom.dropna(subset=["Gene Symbol", "Phylostratum"]).copy()
    dom["symbol_raw"] = dom["Gene Symbol"].astype(str).str.strip()
    direct = []
    named = []
    for symbol in dom["symbol_raw"]:
        if symbol.endswith("_HUMAN") and is_accession(symbol[:-6]):
            direct.append(symbol[:-6])
            named.append("")
        elif is_accession(symbol):
            direct.append(symbol)
            named.append("")
        else:
            direct.append("")
            named.append(symbol.upper())
    dom["acc_direct"] = direct
    dom["symbol"] = named
    dom["rank"] = pd.to_numeric(dom["Phylostratum"], errors="coerce")
    dom = dom.dropna(subset=["rank"])
    by_acc = dom[dom.acc_direct.ne("")].rename(columns={"acc_direct": "acc"})
    by_name = dom[dom.symbol.ne("")].merge(symbols, on="symbol", how="inner")
    both = pd.concat([by_acc, by_name], ignore_index=True)
    both["source"] = "Domazet-Loso 2010"
    both["proteome"] = "HUMAN"
    both["species_label"] = "Human"
    both["query_taxid"] = 9606
    both["phylostratum"] = both["rank"].astype(int).astype(str)
    both["age_bin"] = "numeric"
    hit = join_meta(both, meta, "HUMAN")
    hit = hit.sort_values("rank").drop_duplicates("db_accession")
    frames.append(hit)
    print("Domazet matched", len(hit), "of symbols", dom.symbol_raw.nunique(), flush=True)
    return pd.concat(frames, ignore_index=True)


def load_hdf_and_founders(parent, rank, names, sgd):
    hdf_frames = []
    founder_rows = []
    family_frames = []
    for proteome, kind, sheet_id, taxid, label, group in BARRERA:
        hdf = pd.read_excel(FILES[kind], sheet_name=f"{sheet_id}_HDF_gene_ages")
        hdf = hdf.rename(columns={"#gene": "gene", "phylostratum": "hdf_stratum", "rank": "hdf_rank"})
        hdf["hdf_rank"] = pd.to_numeric(hdf["hdf_rank"], errors="coerce")
        hdf["gene"] = hdf["gene"].astype(str).str.strip()
        if proteome == "YEAST":
            hdf["acc"] = hdf["gene"].map(sgd)
            hdf = hdf.explode("acc")
        else:
            hdf["acc"] = hdf["gene"].map(accession)
        hdf = hdf.dropna(subset=["acc", "hdf_rank"])
        hdf["proteome"] = proteome
        hdf["species_label"] = label
        hdf["query_taxid"] = taxid
        hdf_frames.append(hdf)
        summary = pd.read_excel(FILES[kind], sheet_name=f"{sheet_id}_founder_summary")
        summary["proteome"] = proteome
        summary["species_label"] = label
        if proteome == "ARATH":
            print("founder summary columns", list(summary.columns), flush=True)
        founder_rows.append(summary)
        events = pd.read_excel(FILES[kind], sheet_name=f"{sheet_id}_founder_events")
        events = events.rename(columns={"#gene_family": "genes"})
        before = len(events)
        events["rank_i"] = pd.to_numeric(events["rank"], errors="coerce")
        events["size_i"] = pd.to_numeric(events["family_size"], errors="coerce")
        events = events.dropna(subset=["genes", "phylostratum", "rank_i", "size_i"]).copy()
        events = events[events["size_i"] > 0]
        events["rank_i"] = events["rank_i"].astype(int)
        events["size_i"] = events["size_i"].round().astype(int)
        events["family_id"] = [f"{proteome}:{i}" for i in range(len(events))]
        strata = {}
        for stratum in events["phylostratum"].astype(str).unique():
            age_name, age_taxid = mga.classify(stratum, 100, taxid, parent, rank, names)
            strata[stratum] = refine(age_name, age_taxid, rank)
        events["age_bin"] = events["phylostratum"].astype(str).map(strata)
        events = events.reset_index(drop=True)
        events["gene"] = events["genes"].astype(str).str.split(",")
        linked = events.explode("gene")
        linked["gene"] = linked["gene"].str.strip()
        linked = linked[linked["gene"].ne("") & ~linked["gene"].str.lower().isin(["nan", "none"])]
        if proteome == "YEAST":
            linked["acc"] = linked["gene"].map(sgd)
            linked = linked.explode("acc")
        else:
            linked["acc"] = linked["gene"].map(accession)
        linked = linked.dropna(subset=["acc"])
        linked["proteome"] = proteome
        linked["species_label"] = label
        family_frames.append(linked[["proteome", "species_label", "acc", "phylostratum", "rank_i", "size_i", "age_bin", "family_id"]].rename(columns={"rank_i": "rank", "size_i": "family_size"}))
        print("founders", proteome, "families", len(events), "of", before, "hdf", len(hdf), flush=True)
    hdf = pd.concat(hdf_frames, ignore_index=True)
    founders = pd.concat(founder_rows, ignore_index=True)
    families = pd.concat(family_frames, ignore_index=True)
    families = families[["proteome", "species_label", "acc", "phylostratum", "rank", "family_size", "age_bin", "family_id"]]
    return hdf, founders, families


def curves(ax, sub, bin_col, bins, colors, labels):
    for b in bins:
        s = sub[sub[bin_col].eq(b)].dropna(subset=["log10_neff", "plddt_global"])
        if len(s) < 40 or s.log10_neff.nunique() < 4:
            continue
        try:
            s = s.copy()
            s["q"] = pd.qcut(s.log10_neff, 6, duplicates="drop")
        except ValueError:
            continue
        grouped = s.groupby("q", observed=True)
        ax.plot(
            grouped.log10_neff.median(), grouped.plddt_global.median(),
            color=colors[b], lw=2.0, marker="o", ms=3.5, label=labels[b],
        )
    style(ax)


def scatter_sample(ax, sub, bin_col, bins, colors):
    for b in bins:
        s = sub[sub[bin_col].eq(b)].dropna(subset=["log10_neff", "plddt_global"])
        if len(s) > 1800:
            s = s.sample(1800, random_state=1)
        if s.empty:
            continue
        ax.scatter(s.log10_neff, s.plddt_global, s=3, c=colors[b], alpha=0.12, linewidths=0, rasterized=True)


def neff_gap(sub, bin_col, old, young):
    """Median pLDDT difference between two classes inside the same Neff slice."""
    both = sub[sub[bin_col].isin([old, young])].dropna(subset=["log10_neff", "plddt_global"])
    if len(both) < 80:
        return None
    try:
        both = both.copy()
        both["q"] = pd.qcut(both.log10_neff, 4, duplicates="drop")
    except ValueError:
        return None
    gaps = []
    for _, piece in both.groupby("q", observed=True):
        a = piece.loc[piece[bin_col].eq(old), "plddt_global"]
        b = piece.loc[piece[bin_col].eq(young), "plddt_global"]
        if len(a) >= 15 and len(b) >= 15:
            gaps.append(float(a.median() - b.median()))
    if not gaps:
        return None
    return float(np.mean(gaps))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name, flush=True)


def plot_bins(df):
    plot = df[df.age_bin.isin(BINS)].copy()
    order = [row[0] for row in BARRERA if row[0] in set(plot.proteome)]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=140)
    ax = axes[0]
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for b in BINS:
        heights = [(plot[plot.proteome.eq(p)].age_bin.eq(b)).mean() for p in order]
        ax.bar(x, heights, bottom=bottom, color=BIN_COLOR[b], width=0.78, label=BIN_LABEL[b])
        bottom += np.array(heights)
    labels = []
    for proteome, _k, _s, _t, label, _g in BARRERA:
        if proteome not in order:
            continue
        n = int((df.proteome.eq(proteome)).sum())
        labels.append(f"{label}\nn={n}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of matched proteins")
    ax.set_title("Age class, including budding yeast")
    style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax = axes[1]
    width = 0.18
    for gi, proteome in enumerate(order):
        data, pos = [], []
        for bi, b in enumerate(BINS):
            values = plot.loc[(plot.proteome.eq(proteome)) & (plot.age_bin.eq(b)), "plddt_global"].dropna()
            if len(values) < 20:
                continue
            data.append(values.to_numpy())
            pos.append(bi + (gi - (len(order) - 1) / 2) * (width * 0.72))
        if not data:
            continue
        bp = ax.boxplot(
            data, positions=pos, widths=width * 0.65, showfliers=False, patch_artist=True,
            medianprops={"color": "black", "linewidth": 0.8},
            boxprops={"linewidth": 0.4}, whiskerprops={"linewidth": 0.6}, capprops={"linewidth": 0.6},
        )
        for box in bp["boxes"]:
            box.set_facecolor(SPECIES_COLOR[proteome])
            box.set_alpha(0.85)
    ax.set_xticks(range(len(BINS)))
    ax.set_xticklabels([BIN_LABEL[b] for b in BINS], rotation=15, ha="right")
    ax.set_ylabel("Global pLDDT")
    ax.set_ylim(20, 100)
    ax.set_title("Confidence by age")
    style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SPECIES_COLOR[p], label=lab) for p, _k, _s, _t, lab, _g in BARRERA if p in order]
    ax.legend(handles=handles, frameon=False, fontsize=6, ncol=2, loc="lower left")
    fig.suptitle("Barrera-Redondo 2023 ages joined by UniProt accession. Yeast systematic names via SGD dbxref.", fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    save(fig, "suite_bins_with_yeast")


def plot_neff(df, path_name, title, ordered=False):
    use = df[df.age_bin.isin(BINS)].copy() if "age_bin" in df.columns else df
    if ordered:
        use = use[use.frac_disordered < 0.2]
    specs = [(row[0], row[4]) for row in BARRERA]
    if (df.proteome.eq("HUMAN") & df.source.eq("Lotharukpong 2023")).any():
        specs.append(("HUMAN", "Human"))
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 10.2), dpi=130, sharex=True, sharey=True)
    for ax, (proteome, label) in zip(axes.ravel(), specs):
        sub = use[use.proteome.eq(proteome) & use.source.isin(["Barrera-Redondo 2023", "Lotharukpong 2023"])]
        if proteome == "HUMAN":
            sub = df[(df.proteome.eq("HUMAN")) & (df.source.eq("Lotharukpong 2023"))].copy()
            if ordered:
                sub = sub[sub.frac_disordered < 0.2]
            sub["rank_group"] = pd.cut(sub["rank"], [0, 1, 8, 19, 28], labels=["1", "2-8", "9-19", "20-28"])
            groups = ["1", "2-8", "9-19", "20-28"]
            colors = {"1": BIN_COLOR["all_life"], "2-8": BIN_COLOR["eukaryotes"], "9-19": BIN_COLOR["kingdom_only"], "20-28": BIN_COLOR["species"]}
            labels = {g: f"rank {g}" for g in groups}
            scatter_sample(ax, sub.dropna(subset=["rank_group"]), "rank_group", groups, colors)
            curves(ax, sub.dropna(subset=["rank_group"]), "rank_group", groups, colors, labels)
        else:
            scatter_sample(ax, sub, "age_bin", BINS, BIN_COLOR)
            curves(ax, sub, "age_bin", BINS, BIN_COLOR, BIN_LABEL)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(35, 100)
        gap = None if proteome == "HUMAN" else neff_gap(sub, "age_bin", "all_life", "species")
        if gap is not None:
            ax.text(0.04, 0.06, f"same-Neff gap {gap:.1f}", transform=ax.transAxes, fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("log10(Neff + 1)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Global pLDDT")
    handles = [plt.Line2D([0], [0], color=BIN_COLOR[b], marker="o", lw=2, label=BIN_LABEL[b]) for b in BINS]
    axes[0, 2].legend(handles=handles, frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, path_name)


def plot_named(df):
    use = df[(df.source.eq("Barrera-Redondo 2023")) & (df.age_bin.isin(BINS))].copy()
    metrics = [("plddt_global", "Median pLDDT", (40, 100)), ("log10_neff", "Median log10(Neff + 1)", (0, 4)), ("frac_disordered", "Median disordered fraction", (0, 1))]
    fig, axes = plt.subplots(3, 8, figsize=(18.5, 8.6), dpi=130, sharex="col")
    for col, (proteome, _k, _s, _t, label, _g) in enumerate(BARRERA):
        sub = use[use.proteome.eq(proteome)]
        order = sub.groupby("rank", as_index=False)["phylostratum"].first().sort_values("rank")
        for row, (column, ylabel, ylim) in enumerate(metrics):
            ax = axes[row, col]
            ys, ticks = [], []
            for _, item in order.iterrows():
                piece = sub[sub["rank"].eq(item["rank"])]
                if len(piece) < 15 or piece[column].notna().sum() < 15:
                    continue
                ys.append(float(piece[column].median()))
                ticks.append(str(item["phylostratum"]))
            ax.plot(range(len(ys)), ys, color=SPECIES_COLOR[proteome], marker="o", ms=3, lw=1.4)
            ax.set_ylim(*ylim)
            if row == 0:
                ax.set_title(label, fontsize=9)
            if row == 2:
                ax.set_xticks(range(len(ticks)))
                ax.set_xticklabels(ticks, rotation=90, fontsize=5)
            else:
                ax.set_xticks([])
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            style(ax)
    fig.suptitle("Each named GenEra level. Rank 1, at the left of every panel, is the oldest level.", fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, "suite_named_ranks")


def plot_panel(df):
    use = df[df.source.eq("Barrera-Redondo 2023") & df.age_bin.isin(BINS) & df.panel_bin.isin(PANEL_BINS)]
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.2), dpi=130)
    for ax, (proteome, _k, _s, _t, label, _g) in zip(axes.ravel(), BARRERA):
        sub = use[use.proteome.eq(proteome)]
        mat = pd.crosstab(sub.age_bin, sub.panel_bin).reindex(index=BINS, columns=PANEL_BINS).fillna(0)
        share = mat.div(mat.sum(axis=1).replace(0, np.nan), axis=0)
        im = ax.imshow(share.to_numpy(), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(PANEL_BINS)))
        ax.set_xticklabels([PANEL_LABEL[b] for b in PANEL_BINS], rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(len(BINS)))
        ax.set_yticklabels([BIN_LABEL[b] for b in BINS], fontsize=6)
        ax.set_title(f"{label} n={len(sub)}", fontsize=9)
        for i in range(len(BINS)):
            for j in range(len(PANEL_BINS)):
                value = share.to_numpy()[i, j]
                if np.isnan(value):
                    continue
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=6, color="black" if value < 0.65 else "white")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02, label="Share of the GenEra class")
    fig.suptitle("GenEra age against the 47-species panel label. Each row sums to 100%.", fontsize=12)
    save(fig, "suite_panel_agreement")


def plot_hdf(hdf, ages):
    raw = ages[ages.source.eq("Barrera-Redondo 2023")][["acc", "proteome", "species_label", "rank", "plddt_global"]].drop_duplicates(["acc", "proteome"])
    hit = hdf.merge(raw, on=["acc", "proteome"], how="inner", suffixes=("", "_raw"))
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 7.0), dpi=130, sharex=True, sharey=True)
    for ax, (proteome, _k, _s, _t, label, _g) in zip(axes.ravel(), BARRERA):
        sub = hit[hit.proteome.eq(proteome)].dropna(subset=["rank", "hdf_rank", "plddt_global"])
        if sub.empty:
            ax.set_axis_off()
            continue
        older = sub["hdf_rank"] < sub["rank"]
        ax.scatter(sub["rank"], sub["hdf_rank"], c=sub["plddt_global"], cmap="viridis_r", s=10, alpha=0.7, linewidths=0, rasterized=True)
        limit = max(sub["rank"].max(), sub["hdf_rank"].max())
        ax.plot([1, limit], [1, limit], color="#666666", lw=0.8)
        ax.set_title(f"{label}\n{int(older.sum())}/{len(sub)} moved older", fontsize=8)
        style(ax)
    for ax in axes[-1, :]:
        ax.set_xlabel("Original rank")
    for ax in axes[:, 0]:
        ax.set_ylabel("HDF rank")
    fig.suptitle("Genes in the homology-detection-failure table. A point below the line was reassigned to an older level. Color is pLDDT.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "suite_hdf")
    paired = hit.dropna(subset=["rank", "hdf_rank"])
    delta = paired["rank"] - paired["hdf_rank"]
    print(
        "HDF joined", len(paired),
        "moved older", int((delta > 0).sum()),
        "unchanged", int((delta == 0).sum()),
        "moved younger", int((delta < 0).sum()),
        flush=True,
    )


def plot_founders(founders, families, ages):
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.4), dpi=130)
    for ax, (proteome, _k, _s, _t, label, _g) in zip(axes.ravel(), BARRERA):
        sub = founders[founders.proteome.eq(proteome)].sort_values("phylorank")
        ax.bar(range(len(sub)), sub["#number_of_founders"], color=SPECIES_COLOR[proteome])
        ax.set_title(label, fontsize=9)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub["phylostratum"], rotation=90, fontsize=5)
        style(ax)
    axes[0, 0].set_ylabel("New gene families")
    axes[1, 0].set_ylabel("New gene families")
    fig.suptitle("Founder events: new gene families at each named level.", fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    save(fig, "suite_founders")

    young = families[families.age_bin.isin(["family", "species"])]
    plddt = ages[ages.source.eq("Barrera-Redondo 2023")][["acc", "proteome", "plddt_global"]].drop_duplicates(["acc", "proteome"])
    joined = young.merge(plddt, on=["acc", "proteome"], how="inner")
    family_med = joined.groupby(["proteome", "species_label", "family_id", "family_size"], as_index=False).plddt_global.median()
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=140)
    for proteome, _k, _s, _t, label, _g in BARRERA:
        sub = family_med[family_med.proteome.eq(proteome)]
        if sub.empty:
            continue
        ax.scatter(np.log10(sub.family_size), sub.plddt_global, s=12, alpha=0.35, c=SPECIES_COLOR[proteome], label=label, linewidths=0)
    ax.set_xlabel("log10(family size)")
    ax.set_ylabel("Median pLDDT of the family")
    ax.set_title("Young families only (family or species level)")
    style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, "suite_family_size")


def plot_representativeness(df):
    use = df[df.source.eq("Barrera-Redondo 2023")].dropna(subset=["taxonomic_representativeness", "plddt_global"]).copy()
    use["score_bin"] = pd.cut(use.taxonomic_representativeness, bins=[0, 30, 50, 70, 90, 100], include_lowest=True)
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.6), dpi=130, sharey=True)
    for ax, (proteome, _k, _s, _t, label, _g) in zip(axes.ravel(), BARRERA):
        sub = use[use.proteome.eq(proteome)]
        med = sub.groupby("score_bin", observed=True).plddt_global.median()
        n = sub.groupby("score_bin", observed=True).size()
        ax.plot(range(len(med)), med.to_numpy(), marker="o", color=SPECIES_COLOR[proteome])
        ax.set_xticks(range(len(med)))
        ax.set_xticklabels([str(idx) for idx in med.index], rotation=30, ha="right", fontsize=6)
        ax.set_title(label, fontsize=9)
        ax.set_ylim(40, 100)
        style(ax)
        if len(n):
            ax.text(0.04, 0.08, f"≤30 n={int(sub.taxonomic_representativeness.le(30).sum())}", transform=ax.transAxes, fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Median pLDDT")
    fig.suptitle("Taxonomic representativeness. Scores at or below 30 are the paper's contamination flag.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "suite_representativeness")


def plot_lddt(df, name, title):
    use = df.dropna(subset=["age_bin"]).copy()
    sources = list(use.source.drop_duplicates())
    # one panel per source-species with at least 25 structures
    keys = []
    for (source, proteome), sub in use.groupby(["source", "proteome"]):
        if sub.lddt_ca.notna().sum() >= 25:
            keys.append((source, proteome, sub.species_label.iloc[0], sub))
    if not keys:
        print("no lddt overlap", flush=True)
        return
    cols = 4
    rows = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 3.2 * rows), dpi=130)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(keys):]:
        ax.set_axis_off()
    for ax, (source, proteome, label, sub) in zip(axes, keys):
        if sub.age_bin.isin(BINS).any() and not (sub.age_bin.eq("numeric").all()):
            levels = BINS
            labels = [BIN_LABEL[b] for b in BINS]
        else:
            ranks = sorted(sub["rank"].dropna().unique())
            levels = ranks
            labels = [str(int(r)) if float(r).is_integer() else str(r) for r in ranks]
        fracs, meds, xpos = [], [], []
        for i, level in enumerate(levels):
            if sub.age_bin.isin(BINS).any() and not (sub.age_bin.eq("numeric").all()):
                piece = sub[sub.age_bin.eq(level)]
            else:
                piece = sub[sub["rank"].eq(level)]
            if len(piece) < 20:
                continue
            fracs.append(piece.lddt_ca.notna().mean())
            med = piece.lddt_ca.median()
            meds.append(med if pd.notna(med) else np.nan)
            xpos.append(i)
        ax.bar(xpos, fracs, color="#4c78a8", width=0.7)
        ax.set_ylim(0, 1)
        ax.set_title(f"{label}\n{source.split()[0]}", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(xpos, meds, color="#922b21", marker="o", ms=3)
        ax2.set_ylim(0, 1)
        ax.set_xticks(xpos)
        ax.set_xticklabels([labels[i] for i in xpos], rotation=40, ha="right", fontsize=6)
        style(ax)
        if ax is axes[0]:
            ax.set_ylabel("Fraction with a structure comparison")
            ax2.set_ylabel("Median lDDT")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, name)


def plot_older(older):
    numeric = older[older.age_bin.eq("numeric")].copy()
    if len(numeric):
        grouped = list(numeric.groupby(["source", "proteome"]))
        fig, axes = plt.subplots(1, len(grouped), figsize=(3.3 * len(grouped), 4.2), dpi=130, sharey=True)
        axes = np.atleast_1d(axes)
        for ax, ((source, proteome), sub) in zip(axes, grouped):
            order = sorted(sub["rank"].dropna().unique())
            ys = []
            xs = []
            for rank_value in order:
                piece = sub[sub["rank"].eq(rank_value)]
                if len(piece) < 30:
                    continue
                xs.append(rank_value)
                ys.append(float(piece.plddt_global.median()))
            ax.plot(xs, ys, marker="o", ms=3.5, color=SPECIES_COLOR.get(proteome, "#333333"))
            pair = sub.dropna(subset=["rank", "plddt_global"])
            rho, _pvalue = spearmanr(pair["rank"], pair["plddt_global"]) if len(pair) >= 30 else (np.nan, np.nan)
            ax.set_title(f"{sub.species_label.iloc[0]}\n{source}\nrho={rho:.2f}", fontsize=8)
            ax.set_xlabel("Rank in that paper")
            ax.set_ylim(40, 100)
            style(ax)
        axes[0].set_ylabel("Median global pLDDT")
        fig.suptitle("Older published maps. Rank 1 is the oldest level in each of these papers.", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        save(fig, "suite_older_ranks")

    neme = older[older.source.eq("Neme 2013") & older.age_bin.isin(BINS)]
    if len(neme):
        species = list(neme.groupby("proteome"))
        fig, axes = plt.subplots(1, len(species), figsize=(4.2 * len(species), 4.3), dpi=130, sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (proteome, sub) in zip(axes, species):
            scatter_sample(ax, sub, "age_bin", BINS, BIN_COLOR)
            curves(ax, sub, "age_bin", BINS, BIN_COLOR, BIN_LABEL)
            ax.set_title(sub.species_label.iloc[0], fontsize=10)
            ax.set_xlabel("log10(Neff + 1)")
            ax.set_ylim(35, 100)
            gap = neff_gap(sub, "age_bin", "all_life", "species")
            if gap is not None:
                ax.text(0.04, 0.06, f"same-Neff gap {gap:.1f}", transform=ax.transAxes, fontsize=7)
        axes[0].set_ylabel("Global pLDDT")
        handles = [plt.Line2D([0], [0], color=BIN_COLOR[b], marker="o", lw=2, label=BIN_LABEL[b]) for b in BINS]
        axes[-1].legend(handles=handles, frameon=False, fontsize=7, loc="lower right")
        fig.suptitle("Neme 2013 ages, from the TaxID of the oldest hit, at matched alignment depth.", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        save(fig, "suite_older_neff")
        # panel agreement for Neme
        use = neme[neme.panel_bin.isin(PANEL_BINS)]
        fig, axes = plt.subplots(1, use.proteome.nunique(), figsize=(4.4 * use.proteome.nunique(), 4.2), dpi=130)
        axes = np.atleast_1d(axes)
        for ax, (proteome, sub) in zip(axes, use.groupby("proteome")):
            mat = pd.crosstab(sub.age_bin, sub.panel_bin).reindex(index=BINS, columns=PANEL_BINS).fillna(0)
            share = mat.div(mat.sum(axis=1).replace(0, np.nan), axis=0)
            ax.imshow(share.to_numpy(), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(range(len(PANEL_BINS)))
            ax.set_xticklabels([PANEL_LABEL[b] for b in PANEL_BINS], rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(BINS)))
            ax.set_yticklabels([BIN_LABEL[b] for b in BINS], fontsize=7)
            ax.set_title(sub.species_label.iloc[0], fontsize=10)
            for i in range(len(BINS)):
                for j in range(len(PANEL_BINS)):
                    value = share.to_numpy()[i, j]
                    if np.isnan(value):
                        continue
                    ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=6)
        fig.suptitle("Neme 2013 age against the 47-species panel label.", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        save(fig, "suite_older_panel")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parent, rank, names = mga.load_taxdump(TAXDUMP)
    meta = load_meta()
    sgd = load_sgd()
    ages = barrera_genes(sgd)
    ages = assign_names(ages, parent, rank, names)
    parts = []
    for proteome, *_rest in BARRERA:
        hit = join_meta(ages[ages.proteome.eq(proteome)], meta, proteome)
        hit = hit.sort_values("rank").drop_duplicates("db_accession")
        print(proteome, "matched", hit.db_accession.nunique(), "rows", len(hit), flush=True)
        parts.append(hit)
    human = load_human()
    parts.append(join_meta(human, meta, "HUMAN"))
    barrera = pd.concat(parts, ignore_index=True)
    barrera["log10_neff"] = np.log10(barrera.neff.clip(lower=0) + 1)
    print("YEAST in v6 P34111", int(meta[(meta.proteome.eq("YEAST")) & (meta.db_accession.eq("P34111"))].shape[0]), flush=True)

    summary_rows = []
    use = barrera[barrera.source.eq("Barrera-Redondo 2023") & barrera.age_bin.isin(BINS)]
    for proteome, _k, _s, _t, label, _g in BARRERA:
        for age_bin in BINS:
            piece = use[(use.proteome.eq(proteome)) & (use.age_bin.eq(age_bin))]
            summary_rows.append({
                "proteome": proteome,
                "species": label,
                "age_bin": age_bin,
                "n": int(len(piece)),
                "plddt_median": float(piece.plddt_global.median()) if len(piece) else np.nan,
                "neff_median": float(piece.neff.median()) if len(piece) else np.nan,
                "disorder_median": float(piece.frac_disordered.median()) if len(piece) else np.nan,
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "suite_bin_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)

    print("SAME-NEFF GAPS all-life minus species", flush=True)
    for proteome, _k, _s, _t, label, _g in BARRERA:
        sub = barrera[(barrera.proteome.eq(proteome)) & (barrera.age_bin.isin(BINS))]
        print(label, "all", neff_gap(sub, "age_bin", "all_life", "species"),
              "ordered", neff_gap(sub[sub.frac_disordered < 0.2], "age_bin", "all_life", "species"), flush=True)

    plot_bins(barrera)
    plot_neff(barrera, "suite_neff_curves", "pLDDT against alignment depth. Lines are medians inside Neff slices. The number is the all-life minus species pLDDT gap at matched Neff.")
    plot_neff(barrera, "suite_neff_curves_ordered", "Same comparison, restricted to proteins with disordered fraction below 0.2.", ordered=True)
    plot_named(barrera)
    plot_panel(barrera)
    plot_representativeness(barrera)
    plot_lddt(barrera[barrera.source.eq("Barrera-Redondo 2023")], "suite_lddt", "Experimental comparison by GenEra age. Bars: fraction with an lDDT. Red: median lDDT.")

    hdf, founders, families = load_hdf_and_founders(parent, rank, names, sgd)
    plot_hdf(hdf, barrera)
    plot_founders(founders, families, barrera)

    older = load_older(meta, parent, rank)
    older["log10_neff"] = np.log10(older.neff.clip(lower=0) + 1)
    plot_older(older)
    plot_lddt(older, "suite_older_lddt", "Experimental comparison for the older maps. Bars: fraction with an lDDT. Red: median lDDT.")
    print("done", flush=True)


if __name__ == "__main__":
    main()
