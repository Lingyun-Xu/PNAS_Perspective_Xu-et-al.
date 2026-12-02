#!/usr/bin/env python3
"""Main-text Fig. 1 panels redrawn with AFDB v6 data, reusing the plotting code of the original figure scripts
(workstation; only data and colours changed; no axis labels, tick labels or legends, as in the originals):
  a  density + box plot   AF2_fasta/redo_PDB/extracted_AF2_model_organisms/plddt_vs_species.ipynb, cells 42 and 43
  b  pLDDT vs MSA depth    uniclust30_MSA/Refer_back_to folder_names_and_calculate_MSA_depth.ipynb, cell 44
  c  pLDDT vs distance     AF2_clustering/Plot_Plants_that_have_PDB.ipynb, cell 28
  d-g distance PDFs, JSD  AF2_clustering/Plots_now_for_paper.ipynb, cells 18 (and the yeast/human copies) and 40
  h-k MSA-depth PDFs, JSD uniclust30_MSA/Refer_back_to folder_names_and_calculate_MSA_depth.ipynb, cells 47-50
Data (SI_2026/datasets):
  a, b  Dataset S5 merged_neff.parquet: global pLDDT, seven groups, AFDB MSA depth; 991,829 merged AFDB v6 proteins
  c     Dataset S12 FigS06_S07/template_distances.parquet: closest-template distance (ESM-2 distance between the protein
        and the closest template listed in its AFDB v6 model); the 946,037 models with templates
  d-k   the four plant proteomes (Arabidopsis, rice, maize, soybean), E. coli K-12, S. cerevisiae S288C and H. sapiens
        (proteome column of Dataset S7 merged_per_protein.parquet), joined to the same data
  Neff versions (2 Nov 2026): b and h-k with the Neff of the OpenProteinSet alignment assigned to each
        protein (Dataset S5 neff; the rows of SI Fig. S5B, which plots log10(Neff + 1)), the same species
  Neff/length versions (4 Nov 2026): the same proteins with Neff divided by the query length
        (Dataset S5 neff_per_len), the quantity of the original panel b
  AF2-style Neff versions (4 Nov 2026): the same proteins with Dataset S5 AF2-style_Neff, the same
        alignments with the depth measure of Jumper et al. 2021
  AF2-style Neff/length versions (4 Nov 2026): AF2-style_Neff divided by the query length (query_length,
        the denominator of the Neff/length versions)
  Nearest-PDB version of the species panel c (4 Nov 2026): the same file, d_nearest_now (ESM-2 distance
        to the nearest sequence of the September 2026 PDB, own chains removed)
Extra x ticks on d-k (2 Nov 2026), as in the original panels: where the plant curve and the curve of
the compared species cross (with several crossings, the one at which the shares of proteins below x differ most);
positions, shares, KS D and the pointwise-JSD peaks are written to statistics/jsd_*.tsv
Colours: groups as in the January 2026 version of panel a, with a new colour for parasitic worms (seventh group of
AFDB v6); species as in the original b-k. No colour is used for two different things.
Usage: python fig1_panels.py <SI_2026/datasets> <output dir> [panels, e.g. a b c d-g h-k]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from scipy.spatial.distance import jensenshannon
from scipy.stats import gaussian_kde, pearsonr, spearmanr

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
JOBS = sys.argv[3:] or ["a", "b", "c", "d-g", "h-k"]
OUT.mkdir(parents=True, exist_ok=True)
STATS = OUT.parent / "statistics"          # JSD values and axis ranges (the figure folder keeps only images)
STATS.mkdir(parents=True, exist_ok=True)
GROUP_COLORS = {"Archaea": "#787979", "Bacteria": "#8219F7", "Fungi": "#985B0B", "Animalia": "#E41E88",
                "Viridiplantae": "#0eb519", "Protist": "#FEE127", "Parasitic Worms": "#17BECF"}
SPECIES_COLORS = {"PLANT": "#0eb519", "HUMAN": "#E41E26", "YEAST": "#F68A21", "ECOLI": "#3D5BA9"}
SPECIES_PROTEOMES = {"PLANT": ("_ARATH", "_ORYSJ", "_MAIZE", "_SOYBN"), "ECOLI": ("_ECOLI",), "YEAST": ("_YEAST",),
                     "HUMAN": ("_HUMAN",)}
# b, c: drawing order (dictionary order; 1 Nov 2026): parasitic worms, protists, plants, Animalia,
# Fungi, Bacteria, Archaea; transparency of each group unchanged (plants the most transparent)
SCATTER_ALPHA = {"Parasitic Worms": 0.35, "Protist": 0.4, "Viridiplantae": 0.1, "Animalia": 0.2, "Fungi": 0.3,
                 "Bacteria": 0.2, "Archaea": 0.5}


def merged():
    m = pd.read_parquet(D / "Dataset_S5_alignment_depth/merged_neff.parquet",
                        columns=["db_accession", "tax_group7", "plddt_global", "msa_raw_depth"])
    return m.rename(columns={"tax_group7": "superkindom", "plddt_global": "plddt"})


def species_of(acc):
    p = pd.read_parquet(D / "Dataset_S7_disorder/merged_per_protein.parquet", columns=["db_accession", "proteome"])
    p = p.dropna(subset=["proteome"]).drop_duplicates("db_accession")
    lab = pd.Series(np.nan, index=p.index, dtype=object)
    for sp, suffixes in SPECIES_PROTEOMES.items():
        lab[p.proteome.str.endswith(suffixes)] = sp
    p["species"] = lab
    p = p.dropna(subset=["species"])
    return acc.map(p.set_index("db_accession").species)


def spine_all(ax, w):
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_linewidth(w)


# ---------------------------------------------------------------- a (cells 42, 43)
def panel_a():
    df = merged()
    df["superkindom"] = df["superkindom"].str.strip()
    plt.figure(figsize=(12, 8), dpi=700)
    sns.kdeplot(data=df[df["superkindom"] != "Viridiplantae"], x="plddt", hue="superkindom", palette=GROUP_COLORS,
                common_norm=False, common_grid=False, linewidth=4, alpha=1)
    sns.kdeplot(data=df[df["superkindom"] == "Viridiplantae"], x="plddt", hue="superkindom", palette=GROUP_COLORS,
                common_norm=False, common_grid=False, linewidth=4, alpha=1.0)
    plt.xlabel("")
    plt.ylabel("")
    plt.xlim(0, 110)
    plt.ylim(0, 0.14)          # AFDB v6: the archaeal and bacterial peaks reach 0.126 (0-0.1 in the AFDB v4 figure)
    plt.xticks([0, 20, 40, 60, 80, 100], [])
    plt.yticks([0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14], [])
    plt.tick_params(axis="both", width=3, length=6)
    sns.despine()
    ax = plt.gca()
    spine_all(ax, 3)
    ymax = max(line.get_ydata().max() for line in ax.get_lines())
    plt.legend([], [], frameon=False)
    plt.savefig(OUT / "Fig1a_density.png", dpi=700)
    plt.close()
    print("a density: highest density", round(float(ymax), 4), "(y axis 0-0.14)", flush=True)

    plt.figure(figsize=(12, 8), dpi=700)
    custom_order = ["Archaea", "Bacteria", "Fungi", "Animalia", "Viridiplantae", "Protist", "Parasitic Worms"]
    flierprops = dict(marker="o", markerfacecolor="black", markersize=0.3, linestyle="none")
    ax = sns.boxplot(data=df, x="plddt", y="superkindom", hue="superkindom", palette=GROUP_COLORS, orient="h",
                     linewidth=4, width=0.7, order=custom_order, hue_order=custom_order, whis=(5, 95),
                     flierprops=flierprops, legend=False, dodge=False)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    plt.yticks([], [])
    plt.xlabel("")
    plt.ylabel("")
    plt.xlim(20, 100)
    plt.xticks([20, 40, 60, 80, 100], [])
    plt.tick_params(axis="both", width=6, length=12)
    sns.despine(left=True, right=False, top=True)
    for side in ("right", "top", "bottom", "left"):
        ax.spines[side].set_linewidth(6)
    plt.savefig(OUT / "Fig1a_boxplot.png", dpi=700)
    plt.close()
    print("a box plot: order top to bottom", custom_order, flush=True)


# ---------------------------------------------------------------- b, c (cell 44; cell 28)
def scatter_fit(df, xcol, xlim, xticks, out_name, s=15, lw=0.2):
    """original: s=15 with white edges (34,921 points in the AFDB v4 panel b). The *_small_markers variants use s=2
    without edges, because about 1 million points at s=15 cover the panel"""
    plt.figure(figsize=(12, 8), dpi=700)
    for group, alpha in SCATTER_ALPHA.items():
        df_group = df[df["superkindom"] == group]
        sns.scatterplot(data=df_group, x=xcol, y="plddt", hue="superkindom", palette=GROUP_COLORS, alpha=alpha,
                        s=s, linewidth=lw, edgecolor="white")
    sns.regplot(data=df, x=xcol, y="plddt", fit_reg=True, ci=95, scatter=False, color="#434343", truncate=True,
                line_kws={"linewidth": 3}, seed=0)
    plt.xlabel("")
    plt.ylabel("")
    plt.xlim(*xlim)
    plt.ylim(20, 100)
    plt.xticks(xticks, [])
    plt.yticks([20, 40, 60, 80, 100], [])
    plt.tick_params(axis="both", width=3, length=6)
    ax = plt.gca()
    spine_all(ax, 3)
    ax.legend().remove()
    sns.despine()
    plt.savefig(OUT / out_name, dpi=700)
    plt.close()
    print(out_name, "points", len(df), {g: int((df.superkindom == g).sum()) for g in SCATTER_ALPHA}, flush=True)


# species versions of b and c (2 Nov 2026): the four plant proteomes, E. coli, S. cerevisiae and
# H. sapiens with the colours and drawing order of the original panels (plants first, then human, yeast, E. coli) and
# the transparencies of the original panel c (cell 28 of Plot_Plants_that_have_PDB.ipynb) in every version; the
# original panel b (cell 44 of the MSA-depth notebook) had plants 1, human 0.1, yeast 0.5, E. coli 0.4
C_SPECIES_ALPHA = {"PLANT": 0.2, "HUMAN": 0.2, "YEAST": 0.5, "ECOLI": 0.4}
# original-size species panel b and its Neff version, unlabelled and labelled (2 Nov 2026): yeast 0.4,
# E. coli 0.5
B_SPECIES_ALPHA = {"PLANT": 0.2, "HUMAN": 0.2, "YEAST": 0.4, "ECOLI": 0.5}
# labelled versions (2 Nov 2026): tick labels at size 18 (the commented tick_params lines of the
# original cells), axis titles and a legend
SPECIES_LABEL = {"PLANT": "Plants (Arabidopsis, rice, maize, soybean)", "HUMAN": r"$\it{H.\ sapiens}$",
                 "YEAST": r"$\it{S.\ cerevisiae}$ S288C", "ECOLI": r"$\it{E.\ coli}$ K-12"}
SPECIES_SHORT = {"HUMAN": r"$\it{H.\ sapiens}$", "YEAST": r"$\it{S.\ cerevisiae}$", "ECOLI": r"$\it{E.\ coli}$"}


def tick_text(t):
    return f"{t:,.0f}" if abs(t) >= 1000 else f"{t:g}"


def label_axes(ax, xticks, yticks, xlabel, ylabel, blank=()):
    """tick labels (none on the extra ticks, which sit next to 0), axis titles; small y values in scientific notation"""
    ax.set_xticks(xticks)
    ax.set_xticklabels(["" if t in blank else tick_text(t) for t in xticks], fontsize=18)
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 4))
    ax.yaxis.set_major_formatter(fmt)
    ax.set_yticks(yticks)
    ax.tick_params(axis="y", labelsize=18)
    ax.yaxis.get_offset_text().set_fontsize(18)
    ax.set_xlabel(xlabel, fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)


def species_scatter(df, xcol, xlim, xticks, alpha_values, out_name, s=15, lw=0.2, xlabel=None):
    """original species panels: one scatter per species in the order of alpha_values, OLS line with 95% band
    (seaborn regplot) over all plotted species; with xlabel, the labelled version (legend with n per species and the
    correlations of the plotted points)"""
    plt.figure(figsize=(12, 8), dpi=700)
    for species, alpha in alpha_values.items():
        df_species = df[df["species"] == species]
        sns.scatterplot(data=df_species, x=xcol, y="plddt", hue="species", palette=SPECIES_COLORS, alpha=alpha, s=s,
                        linewidth=lw, edgecolor="white")
    sns.regplot(data=df, x=xcol, y="plddt", ci=95, scatter=False, color="#434343", truncate=True,
                line_kws={"linewidth": 3}, seed=0)
    plt.xlabel("")
    plt.ylabel("")
    plt.xlim(*xlim)
    plt.ylim(20, 100)
    plt.xticks(xticks, [])
    plt.yticks([20, 40, 60, 80, 100], [])
    plt.tick_params(axis="both", width=3, length=6)
    ax = plt.gca()
    spine_all(ax, 3)
    ax.legend().remove()
    if xlabel:
        label_axes(ax, xticks, [20, 40, 60, 80, 100], xlabel, "Global pLDDT")
        rho, r = spearmanr(df[xcol], df.plddt).correlation, pearsonr(df[xcol], df.plddt)[0]
        handles = [Line2D([0], [0], marker="o", ls="", ms=10, color=SPECIES_COLORS[k],
                          label=f"{SPECIES_LABEL[k]} (n = {int((df.species == k).sum()):,})") for k in alpha_values]
        handles.append(Line2D([0], [0], color="#434343", lw=3,
                              label=f"OLS fit with 95% CI\n(Spearman ρ = {rho:.3f}, Pearson r = {r:.3f})"
                              .replace("-", "−")))
        ax.legend(handles=handles, title="Species", title_fontsize=18, fontsize=16, frameon=False, loc="upper left",
                  bbox_to_anchor=(1.02, 1))
    sns.despine()
    plt.savefig(OUT / out_name, dpi=700, **({"bbox_inches": "tight"} if xlabel else {}))
    plt.close()
    print(out_name, "points", len(df), {k: int((df.species == k).sum()) for k in alpha_values}, flush=True)


def af2style_rows():
    """AF2-style Neff (Dataset S5): the OpenProteinSet alignments of the Neff versions, depth per position as in Jumper
    et al. 2021 (median across positions; identity over the region non-gap in either sequence), in the four species"""
    m = pd.read_parquet(D / "Dataset_S5_alignment_depth/merged_neff.parquet",
                        columns=["db_accession", "plddt_global", "AF2-style_Neff", "query_length"])
    m = m[m["AF2-style_Neff"].notna()].rename(columns={"plddt_global": "plddt", "AF2-style_Neff": "af2style_neff"})
    m["af2style_per_len"] = m.af2style_neff / m.query_length
    m["species"] = species_of(m.db_accession)
    return m.dropna(subset=["species"])


def panel_b_af2style(labeled=False):
    """pLDDT vs AF2-style Neff for the four species (4 Nov 2026), with the marker size and transparencies
    of the original-size species panel b. x axis 0-4000 (the largest value in the four species is 3,722)"""
    species_scatter(af2style_rows(), "af2style_neff", (0, 4000), list(range(0, 4001, 1000)), B_SPECIES_ALPHA,
                    "Fig1b_AF2_style_Neff_labeled.png" if labeled else "Fig1b_AF2_style_Neff.png",
                    xlabel="AF2-style Neff (OpenProteinSet alignment)" if labeled else None)


def panel_b_af2style_length(labeled=False):
    """pLDDT vs AF2-style Neff / length for the four species (4 Nov 2026), the length being that of the
    Neff/length version (the query of the alignment), with the marker size and transparencies of the original-size
    species panel b. x axis 0-30 as the Neff/length version (26 of the 194,689 proteins lie beyond 30 and are in the
    fit only)"""
    species_scatter(af2style_rows(), "af2style_per_len", (0, 30), list(range(0, 31, 5)), B_SPECIES_ALPHA,
                    "Fig1b_AF2_style_Neff_length_labeled.png" if labeled else "Fig1b_AF2_style_Neff_length.png",
                    xlabel="AF2-style Neff / length (OpenProteinSet alignment)" if labeled else None)


def panel_b_species(small=False, labeled=False):
    m = merged()
    m["species"] = species_of(m.db_accession)
    m = m.dropna(subset=["species"])
    if small:
        species_scatter(m, "msa_raw_depth", (0, 20000), [0, 5000, 10000, 15000, 20000], C_SPECIES_ALPHA,
                        "Fig1b_species_small_markers.png", s=2, lw=0)
    else:
        species_scatter(m, "msa_raw_depth", (0, 20000), [0, 5000, 10000, 15000, 20000], B_SPECIES_ALPHA,
                        "Fig1b_species_labeled.png" if labeled else "Fig1b_species.png",
                        xlabel="AFDB MSA depth (number of sequences)" if labeled else None)


def neff_rows():
    """the proteins of SI Fig. S5B (an OpenProteinSet alignment assigned, so Neff is defined) in the four species"""
    m = pd.read_parquet(D / "Dataset_S5_alignment_depth/merged_neff.parquet",
                        columns=["db_accession", "plddt_global", "neff", "neff_per_len"])
    m = m[m.neff_per_len.notna()].rename(columns={"plddt_global": "plddt"})
    m["species"] = species_of(m.db_accession)
    return m.dropna(subset=["species"])


def panel_b_neff_version(labeled=False):
    """pLDDT vs Neff for the four species, original marker size, transparencies as the original-size species panel b.
    x axis 0-6000: Neff reaches 5,517 and about half of the proteins have Neff above 1,000"""
    m = neff_rows()
    species_scatter(m, "neff", (0, 6000), list(range(0, 6001, 1000)), B_SPECIES_ALPHA,
                    "Fig1b_Neff_version_labeled.png" if labeled else "Fig1b_Neff_version.png",
                    xlabel="Neff (OpenProteinSet alignment)" if labeled else None)
    print("Neff above 1,000:", f"{(m.neff > 1000).mean() * 100:.1f}%", "max", round(float(m.neff.max()), 1),
          flush=True)


def panel_b_neff_length_version(labeled=False):
    """pLDDT vs Neff/length for the four species (4 Nov 2026): the quantity of the original panel b, with
    the marker size and transparencies of the original-size species panel b. x axis 0-30 (30 of the 194,689 proteins lie
    beyond 30 and are in the fit only)"""
    species_scatter(neff_rows(), "neff_per_len", (0, 30), list(range(0, 31, 5)), B_SPECIES_ALPHA,
                    "Fig1b_Neff_length_version_labeled.png" if labeled else "Fig1b_Neff_length_version.png",
                    xlabel="Neff / length (OpenProteinSet alignment)" if labeled else None)


def panel_b_species_neff(xmax=120):
    """Neff version (2 Nov 2026): x = Neff per residue (OpenProteinSet alignment assigned to the AFDB v6
    protein; Dataset S5 neff_per_len), the quantity and axis (0-120, cell 44) of the original panel b ('Neff/len');
    small markers, transparencies as panel c. AFDB v6 values stay below about 25 (99.9th percentile 21), so a second
    version shows x 0-30; the fit uses all proteins in both"""
    m = pd.read_parquet(D / "Dataset_S5_alignment_depth/merged_neff.parquet",
                        columns=["db_accession", "plddt_global", "neff_per_len"]).rename(columns={"plddt_global": "plddt"})
    m["species"] = species_of(m.db_accession)
    m = m.dropna(subset=["species", "neff_per_len"])
    ticks = [0, 40, 80, 120] if xmax == 120 else list(range(0, xmax + 1, 10))
    species_scatter(m, "neff_per_len", (0, xmax), ticks, C_SPECIES_ALPHA,
                    "Fig1b_species_neff_small_markers.png" if xmax == 120 else
                    f"Fig1b_species_neff_small_markers_x0-{xmax}.png", s=2, lw=0)
    print(f"Neff per residue beyond {xmax} (not drawn):", m[m.neff_per_len > xmax].species.value_counts().to_dict(),
          flush=True)


def panel_c_species(small=False, labeled=False):
    t = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS06_S07/template_distances.parquet",
                        columns=["db_accession", "plddt_global", "n_templates", "d_template_min"])
    t = t[(t.n_templates.fillna(0) > 0) & np.isfinite(t.d_template_min)].rename(columns={"plddt_global": "plddt"})
    t["species"] = species_of(t.db_accession)
    t = t.dropna(subset=["species"])
    # x axis 0-8 (2 Nov 2026; 26 of the 183,694 proteins lie beyond 8 and are in the fit only)
    if small:
        species_scatter(t, "d_template_min", (0, 8), list(range(9)), C_SPECIES_ALPHA,
                        "Fig1c_species_small_markers.png", s=2, lw=0)
    else:
        species_scatter(t, "d_template_min", (0, 8), list(range(9)), C_SPECIES_ALPHA,
                        "Fig1c_species_labeled.png" if labeled else "Fig1c_species.png",
                        xlabel="Closest-template distance (ESM-2 embedding)" if labeled else None)


def panel_c_species_nearest(labeled=False):
    """1c with the distance to the nearest PDB sequence of the September 2026 PDB instead of the closest template
    (4 Nov 2026): every protein of the four species, because this distance needs no template (196,742;
    13,048 of them modelled without templates). A protein's own chains are removed before the minimum
    (template_esm/compute_distances.py), so the 14,588 proteins with their own structure sit at the distance to their
    nearest other chain. Same x axis as 1c (0-8; the largest distance is 6.4)"""
    t = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS06_S07/template_distances.parquet",
                        columns=["db_accession", "plddt_global", "d_nearest_now"])
    t = t[np.isfinite(t.d_nearest_now)].rename(columns={"plddt_global": "plddt"})
    t["species"] = species_of(t.db_accession)
    t = t.dropna(subset=["species"])
    species_scatter(t, "d_nearest_now", (0, 8), list(range(9)), C_SPECIES_ALPHA,
                    "Fig1c_species_nearest_PDB_labeled.png" if labeled else "Fig1c_species_nearest_PDB.png",
                    xlabel="Nearest-PDB distance, September 2026 (ESM-2 embedding)" if labeled else None)


def panel_b(small=False):
    scatter_fit(merged(), "msa_raw_depth", (0, 20000), [0, 5000, 10000, 15000, 20000],
                "Fig1b_small_markers.png" if small else "Fig1b.png", **({"s": 2, "lw": 0} if small else {}))


def panel_c(small=False):
    t = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS06_S07/template_distances.parquet",
                        columns=["tax_group7", "plddt_global", "n_templates", "d_template_min"])
    t = t[(t.n_templates.fillna(0) > 0) & np.isfinite(t.d_template_min)]
    t = t.rename(columns={"tax_group7": "superkindom", "plddt_global": "plddt"})
    scatter_fit(t, "d_template_min", (0, 7), [0, 1, 2, 3, 4, 5, 6, 7],
                "Fig1c_small_markers.png" if small else "Fig1c.png", **({"s": 2, "lw": 0} if small else {}))


# ---------------------------------------------------------------- d-k (cells 18, 40; cells 47-50)
def kde_and_jsd(data1, data2, grid_points=1000, bandwidth=None, max_data=6, min_data=None):
    min_data = min(data1.min(), data2.min()) if min_data is None else min_data
    grid = np.linspace(min_data, max_data, grid_points)
    kde1 = gaussian_kde(data1, bw_method=bandwidth)
    kde2 = gaussian_kde(data2, bw_method=bandwidth)
    pdf1 = kde1(grid)
    pdf2 = kde2(grid)
    pdf1 /= np.trapz(pdf1, grid)
    pdf2 /= np.trapz(pdf2, grid)
    jsd_value = jensenshannon(pdf1, pdf2, base=2)
    return grid, pdf1, pdf2, jsd_value


def pointwise_jsd(p, q):
    m = (p + q) / 2
    return 0.5 * (p * np.log2((p + 1e-10) / (m + 1e-10)) + q * np.log2((q + 1e-10) / (m + 1e-10)))


def nice_ticks(vmax, n=6):
    """y limit and ticks with a round step (1, 2, 2.5 or 5 x 10^k), about n intervals, a little headroom"""
    raw = vmax * 1.05 / n
    k = 10 ** np.floor(np.log10(raw))
    step = next(s * k for s in (1, 2, 2.5, 5, 10) if s * k >= raw)
    top = float(np.ceil(vmax * 1.05 / step) * step)
    return top, [float(f"{v:.12g}") for v in np.arange(0, top + step / 2, step)]


AXES = []          # (panel, x limits, x ticks, y limits, y ticks) of every panel, for the report


def pdf_comparison(values, max_data, grid_min=None, tick_digits=2):
    """KDEs of plants and of each species (as kde_and_jsd), JSD and pointwise JSD; returns res {species: (grid, pdf
    plant, pdf other, JSD, pointwise JSD)}, the crossing used for the extra tick, the shares of proteins below it, and
    the rows of statistics/jsd_*.tsv"""
    plant = values["PLANT"]
    res = {}
    for sp in ("ECOLI", "YEAST", "HUMAN"):
        grid, pdf_plant, pdf_other, jsd = kde_and_jsd(plant, values[sp], bandwidth="silverman", max_data=max_data,
                                                      min_data=grid_min)
        res[sp] = (grid, pdf_plant, pdf_other, jsd, pointwise_jsd(pdf_plant, pdf_other))
    # extra tick where the two drawn curves cross (as in the original panels); with several crossings, the one at which
    # the shares of proteins below x differ most in the data; shares below the (rounded) tick for the legends
    plant_sorted = np.sort(plant)

    def below(arr, x):
        return np.searchsorted(arr, x, side="right") / len(arr)

    extra, share, rows = {}, {}, []
    for sp, r in res.items():
        grid, p, q = r[0], r[1], r[2]
        other_sorted = np.sort(values[sp])
        d = p - q
        idx = np.where(np.diff(np.sign(d)) != 0)[0]
        cross = grid[idx] + (grid[idx + 1] - grid[idx]) * d[idx] / (d[idx] - d[idx + 1])
        gaps = [abs(below(plant_sorted, x) - below(other_sorted, x)) for x in cross]
        tick = round(float(cross[int(np.argmax(gaps))]), tick_digits)
        extra[sp] = int(tick) if tick_digits <= 0 else tick
        share[sp] = (below(plant_sorted, extra[sp]) * 100, below(other_sorted, extra[sp]) * 100)
        xs = np.unique(np.concatenate([plant_sorted, other_sorted]))
        ks = np.abs(below(plant_sorted, xs) - below(other_sorted, xs))
        rows.append({"species": sp, "jsd_base2": float(r[3]), "n_plants": len(plant), "n_other": len(values[sp]),
                     "extra tick (curves cross)": extra[sp], "plants below (%)": share[sp][0],
                     "other below (%)": share[sp][1], "PDFs cross at": "; ".join(f"{c:.6g}" for c in cross),
                     "KS D": float(ks.max()), "KS location": float(xs[np.argmax(ks)]),
                     "pointwise JSD peak at": float(grid[np.argmax(r[4])])})
    return res, extra, share, rows


def species_pdfs(values, max_data, xlim, xticks, letters, jsd_letter, tag, grid_min=None, suffix="", tick_digits=2,
                 xlabel="", view=None):
    """three PDF panels (plants vs E. coli, yeast, human) and the pointwise JSD panel, in the original style, each also
    as a labelled version (*_labeled.png: tick labels, axis titles, legend and a dashed vertical line at the extra
    tick, in the colour of the compared species, with the shares of proteins below it).
    Extra x tick on each PDF panel where the two PDFs cross (pointwise JSD = 0), rounded to tick_digits; the JSD panel
    gets all three. view {panel letter: x maximum} shows a panel on a narrower x axis, with the same curves and JSD"""
    plant = values["PLANT"]
    res, extra, share, rows = pdf_comparison(values, max_data, grid_min, tick_digits)
    name = suffix.replace("_", " ")
    top, yticks = nice_ticks(max(max(r[1].max(), r[2].max()) for r in res.values()))

    def shown(letter):
        """x limits and regular ticks of a panel"""
        if not view or letter not in view:
            return xlim, xticks
        return (xlim[0], view[letter]), [t for t in xticks if t <= view[letter]]

    def frame():
        plt.figure(figsize=(12, 8), dpi=700)
        for axis in ["top", "bottom", "left", "right"]:
            plt.gca().spines[axis].set_linewidth(5)
        plt.gca().spines["top"].set_visible(False)
        plt.gca().spines["right"].set_visible(False)

    def axes_and_save(ticks, ymax, ytick_list, out, labeled, ylabel, legend_kw, lim=xlim):
        plt.xlabel("")
        plt.ylabel("")
        plt.xlim(*lim)
        plt.ylim(0, ymax)
        plt.xticks(ticks, [])
        plt.yticks(ytick_list, [])
        plt.tick_params(axis="both", width=5, length=6)
        if labeled:
            label_axes(plt.gca(), ticks, ytick_list, xlabel, ylabel, blank=set(ticks) - set(xticks))
            handles, labels = plt.gca().get_legend_handles_labels()
            if legend_kw.pop("interleave", False):     # JSD panel: each curve followed by its dashed line
                k = len(handles) // 2
                order = [i for j in range(k) for i in (j, j + k)]
                handles, labels = [handles[i] for i in order], [labels[i] for i in order]
            plt.legend(handles, labels, fontsize=16, loc="upper right", frameon=True, facecolor="white",
                       edgecolor="none", framealpha=1, **legend_kw)      # white box: dashed lines pass behind it
        plt.tight_layout()
        plt.savefig(out, dpi=700)
        plt.close()

    def dashed(sp, compact=False):
        pl, ot, x = share[sp][0], share[sp][1], tick_text(extra[sp])
        plt.axvline(extra[sp], color=SPECIES_COLORS[sp], linestyle="--", linewidth=3,
                    label=f"crossing {x}: plants {pl:.0f}%, {SPECIES_SHORT[sp]} {ot:.0f}% below" if compact else
                    f"curves cross at {x}; below it: plants {pl:.0f}%, {SPECIES_SHORT[sp]} {ot:.0f}%")

    for sp, letter in zip(("ECOLI", "YEAST", "HUMAN"), letters):
        grid, pdf_plant, pdf_other, jsd, _ = res[sp]
        lim, base = shown(letter)
        ticks = sorted(set(base) | {extra[sp]})
        for labeled in (False, True):
            frame()
            plt.plot(grid, pdf_plant, label=f"{SPECIES_LABEL['PLANT']} (n = {len(plant):,})" if labeled else
                     "PLANT PDF", color=SPECIES_COLORS["PLANT"], linewidth=3)
            plt.fill_between(grid, 0, pdf_plant, color=SPECIES_COLORS["PLANT"], alpha=0.4)
            plt.plot(grid, pdf_other, label=f"{SPECIES_LABEL[sp]} (n = {len(values[sp]):,})" if labeled else
                     f"{sp} PDF", color=SPECIES_COLORS[sp], linewidth=3)
            plt.fill_between(grid, 0, pdf_other, color=SPECIES_COLORS[sp], alpha=0.2)
            if labeled:
                dashed(sp)
            axes_and_save(ticks, top, yticks, OUT / f"Fig1{letter}{suffix}{'_labeled' if labeled else ''}.png",
                          labeled, "Probability density", {"title": f"JSD = {jsd:.3f}", "title_fontsize": 16}, lim)
        AXES.append((f"1{letter}{name}", lim, ticks, (0, top), yticks))
        print(f"{tag} {letter}: plants vs {sp} JSD {jsd:.4f}; extra tick {extra[sp]}; y axis 0-{top}", flush=True)
    jtop, jticks = nice_ticks(max(r[4].max() for r in res.values()))
    lim, base = shown(jsd_letter)
    xticks_jsd = sorted(set(base) | set(extra.values()))
    for labeled in (False, True):
        frame()
        for sp in ("ECOLI", "YEAST", "HUMAN"):
            grid, _, _, jsd, pw = res[sp]
            plt.plot(grid, pw, label=f"Plants vs {SPECIES_LABEL[sp]} (JSD = {jsd:.3f})" if labeled else
                     f"PLANT vs {sp}", color=SPECIES_COLORS[sp], linewidth=3)
            plt.fill_between(grid, 0, pw, color=SPECIES_COLORS[sp], alpha=0.2)
        if labeled:
            for sp in ("ECOLI", "YEAST", "HUMAN"):
                dashed(sp, compact=True)
        axes_and_save(xticks_jsd, jtop, jticks, OUT / f"Fig1{jsd_letter}{suffix}{'_labeled' if labeled else ''}.png",
                      labeled, "Pointwise JSD", {"interleave": True}, lim)
    AXES.append((f"1{jsd_letter}{name}", lim, xticks_jsd, (0, jtop), jticks))
    print(f"{tag} {jsd_letter}: pointwise JSD, y axis 0-{jtop}", flush=True)
    pd.DataFrame(rows).to_csv(STATS / f"jsd_{jsd_letter}{suffix.lower()}.tsv", sep="\t", index=False)
    return {sp: float(r[3]) for sp, r in res.items()}


def panels_dg():
    t = pd.read_parquet(D / "Dataset_S12_source_data_SI_figures/FigS06_S07/template_distances.parquet",
                        columns=["db_accession", "n_templates", "d_template_min"])
    t = t[(t.n_templates.fillna(0) > 0) & np.isfinite(t.d_template_min)]
    t["species"] = species_of(t.db_accession)
    values = {sp: t.loc[t.species == sp, "d_template_min"].to_numpy(float) for sp in SPECIES_COLORS}
    print("d-g n with templates", {k: len(v) for k, v in values.items()}, flush=True)
    return species_pdfs(values, max_data=7, xlim=(0, 7), xticks=[0, 1, 2, 3, 4, 5, 6, 7],
                        letters="def", jsd_letter="g", tag="template distance",
                        xlabel="Closest-template distance (ESM-2 embedding)")


def panels_hk():
    m = merged()
    m["species"] = species_of(m.db_accession)
    values = {sp: m.loc[m.species == sp, "msa_raw_depth"].to_numpy(float) for sp in SPECIES_COLORS}
    print("h-k n", {k: len(v) for k, v in values.items()}, flush=True)
    return species_pdfs(values, max_data=20000, xlim=(0, 20000), xticks=[0, 5000, 10000, 15000, 20000],
                        letters="hij", jsd_letter="k", tag="MSA depth", grid_min=0, tick_digits=-1,
                        xlabel="AFDB MSA depth (number of sequences)")


def panels_hk_neff():
    """h-k with Neff (2 Nov 2026), x axis and grid 0-6000 as the Neff version of b (largest Neff 5,517)"""
    m = neff_rows()
    values = {sp: m.loc[m.species == sp, "neff"].to_numpy(float) for sp in SPECIES_COLORS}
    print("h-k Neff n", {k: len(v) for k, v in values.items()}, flush=True)
    return species_pdfs(values, max_data=6000, xlim=(0, 6000), xticks=list(range(0, 6001, 1000)), letters="hij",
                        jsd_letter="k", tag="Neff", grid_min=0, suffix="_Neff_version", tick_digits=-1,
                        xlabel="Neff (OpenProteinSet alignment)")


def panels_hk_neff_length():
    """h-k with Neff/length (4 Nov 2026), x axis and grid 0-30 as the Neff/length version of b"""
    m = neff_rows()
    values = {sp: m.loc[m.species == sp, "neff_per_len"].to_numpy(float) for sp in SPECIES_COLORS}
    print("h-k Neff/length n", {k: len(v) for k, v in values.items()}, flush=True)
    return species_pdfs(values, max_data=30, xlim=(0, 30), xticks=list(range(0, 31, 5)), letters="hij",
                        jsd_letter="k", tag="Neff/length", grid_min=0, suffix="_Neff_length_version", tick_digits=1,
                        xlabel="Neff / length (OpenProteinSet alignment)")


def panels_hk_af2style():
    """h-k with AF2-style Neff (4 Nov 2026), x axis and grid 0-4000 as the AF2-style version of b"""
    m = af2style_rows()
    values = {sp: m.loc[m.species == sp, "af2style_neff"].to_numpy(float) for sp in SPECIES_COLORS}
    print("h-k AF2-style Neff n", {k: len(v) for k, v in values.items()}, flush=True)
    return species_pdfs(values, max_data=4000, xlim=(0, 4000), xticks=list(range(0, 4001, 1000)), letters="hij",
                        jsd_letter="k", tag="AF2-style Neff", grid_min=0, suffix="_AF2_style_Neff", tick_digits=-1,
                        xlabel="AF2-style Neff (OpenProteinSet alignment)")


def panels_hk_af2style_length():
    """h-k with AF2-style Neff / length (4 Nov 2026), x axis and grid 0-30 as the Neff/length version;
    h-k shown on 0-20 (4 Nov 2026), with the same grid, curves and JSD"""
    m = af2style_rows()
    values = {sp: m.loc[m.species == sp, "af2style_per_len"].to_numpy(float) for sp in SPECIES_COLORS}
    print("h-k AF2-style Neff/length n", {k: len(v) for k, v in values.items()}, flush=True)
    return species_pdfs(values, max_data=30, xlim=(0, 30), xticks=list(range(0, 31, 5)), letters="hij",
                        jsd_letter="k", tag="AF2-style Neff/length", grid_min=0, suffix="_AF2_style_Neff_length", tick_digits=1,
                        xlabel="AF2-style Neff / length (OpenProteinSet alignment)", view={"h": 20, "i": 20, "j": 20, "k": 20})


if __name__ == "__main__":
    for job in JOBS:
        {"a": panel_a, "b": panel_b, "c": panel_c, "d-g": panels_dg, "h-k": panels_hk,
         "b-small": lambda: panel_b(True), "c-small": lambda: panel_c(True),
         "b-species": panel_b_species, "c-species": panel_c_species,
         "b-species-labeled": lambda: panel_b_species(labeled=True),
         "c-species-labeled": lambda: panel_c_species(labeled=True),
         "b-species-small": lambda: panel_b_species(True), "c-species-small": lambda: panel_c_species(True),
         "c-species-nearest": panel_c_species_nearest,
         "c-species-nearest-labeled": lambda: panel_c_species_nearest(True),
         "b-species-neff": panel_b_species_neff, "b-species-neff-x30": lambda: panel_b_species_neff(30),
         "b-neff-version": panel_b_neff_version, "b-neff-version-labeled": lambda: panel_b_neff_version(True),
         "h-k-neff": panels_hk_neff, "b-neff-length": panel_b_neff_length_version,
         "b-neff-length-labeled": lambda: panel_b_neff_length_version(True),
         "h-k-neff-length": panels_hk_neff_length, "b-af2style": panel_b_af2style,
         "b-af2style-labeled": lambda: panel_b_af2style(True), "h-k-af2style": panels_hk_af2style,
         "b-af2style-length": panel_b_af2style_length, "b-af2style-length-labeled": lambda: panel_b_af2style_length(True),
         "h-k-af2style-length": panels_hk_af2style_length}[job]()
    if AXES:                   # one table for all runs: rows of the panels drawn now replace earlier ones
        path = STATS / "axes_fig1.tsv"
        new = pd.DataFrame(AXES, columns=["panel", "x limits", "x ticks", "y limits", "y ticks"])
        if path.exists():
            old = pd.read_csv(path, sep="\t")
            new = pd.concat([old[~old.panel.isin(new.panel)], new])
        new.to_csv(path, sep="\t", index=False)
    print("DONE", JOBS, flush=True)
