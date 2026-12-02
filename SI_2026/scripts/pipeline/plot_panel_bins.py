#!/usr/bin/env python3
"""pLDDT and Neff by 47-species homolog class.

A class is presence inside this panel, not absence from nature. Family is
defined only for rice-maize and mouse-rat. Arabidopsis and soybean have no
sister species here, so they cannot land in the family class.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("/path/to/server_data/conservation/figures")
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["Viridiplantae", "Animalia", "Fungi"]
GROUP_LABEL = {"Viridiplantae": "Plants", "Animalia": "Animals", "Fungi": "Fungi"}
PALETTE = {"Viridiplantae": "#0eb519", "Animalia": "#E41E26", "Fungi": "#F68A21"}
BINS = ["universal", "eukaryote_wide", "kingdom_only", "family_or_genus", "species_only"]
BIN_LABEL = {
    "universal": "All life",
    "eukaryote_wide": "Eukaryotes",
    "kingdom_only": "Kingdom",
    "family_or_genus": "Family",
    "species_only": "Species",
}
BIN_COLOR = {
    "universal": "#1b4f72",
    "eukaryote_wide": "#2e86ab",
    "kingdom_only": "#7f8c8d",
    "family_or_genus": "#f5b041",
    "species_only": "#922b21",
}

df = pd.read_parquet("/path/to/server_data/conservation/panel_strata.parquet")
df = df[df.tax_group7.isin(GROUPS)].copy()
df["log10_neff"] = np.log10(df.neff.clip(lower=0) + 1)

rows = []
for group in GROUPS:
    gsub = df[df.tax_group7 == group]
    for b in BINS:
        s = gsub[gsub.panel_bin == b]
        rows.append({
            "group": group,
            "bin": b,
            "n": int(len(s)),
            "fraction": round(len(s) / len(gsub), 4),
            "plddt_median": round(float(s.plddt_global.median()), 2) if len(s) else None,
            "plddt_q25": round(float(s.plddt_global.quantile(0.25)), 2) if len(s) else None,
            "plddt_q75": round(float(s.plddt_global.quantile(0.75)), 2) if len(s) else None,
            "neff_median": round(float(s.neff.median()), 1) if s.neff.notna().any() else None,
            "neff_q25": round(float(s.neff.quantile(0.25)), 1) if s.neff.notna().any() else None,
            "neff_q75": round(float(s.neff.quantile(0.75)), 1) if s.neff.notna().any() else None,
            "disorder_median": round(float(s.frac_disordered.median()), 3) if s.frac_disordered.notna().any() else None,
        })
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "panel_bin_summary.csv", index=False)

print("OVERALL")
for group in GROUPS:
    s = df[df.tax_group7 == group]
    print(group, "n", len(s), "median_plddt", round(float(s.plddt_global.median()), 2),
          "mean_plddt", round(float(s.plddt_global.mean()), 2),
          "median_neff", round(float(s.neff.median()), 1))

print("COMPOSITION COUNTERFACTUAL mean pLDDT")
means = summary.set_index(["group", "bin"]).plddt_median
# Use actual means, not medians, for the mix.
actual_mean = df.groupby(["tax_group7", "panel_bin"]).plddt_global.mean()
weight = df.groupby(["tax_group7", "panel_bin"]).size()
weight = weight / weight.groupby(level=0).sum()
for source, mix in (("Viridiplantae", "Animalia"), ("Animalia", "Viridiplantae")):
    total = 0.0
    for b in BINS:
        if (source, b) not in actual_mean.index or (mix, b) not in weight.index:
            continue
        if weight.loc[(mix, b)] == 0 or pd.isna(actual_mean.loc[(source, b)]):
            continue
        total += float(weight.loc[(mix, b)]) * float(actual_mean.loc[(source, b)])
    print(f"means from {source}, weights from {mix}: {total:.2f}")

print("LOW CONFIDENCE share pLDDT < 70")
for group in GROUPS:
    s = df[df.tax_group7 == group]
    low = s[s.plddt_global < 70]
    share = (low.panel_bin.isin(["family_or_genus", "species_only"])).mean()
    print(group, "below70", len(low), "of", len(s),
          "narrow_among_below70", round(float(share), 3))

print("RICE MAIZE SPECIES NEFF")
for proteome in ("ORYSJ", "MAIZE", "ARATH", "SOYBN"):
    s = df[(df.proteome == proteome) & (df.panel_bin == "species_only")]
    print(proteome, "n", len(s),
          "plddt", round(float(s.plddt_global.median()), 2),
          "neff q", [round(float(s.neff.quantile(q)), 1) for q in (0.25, 0.5, 0.75)],
          "disorder", round(float(s.frac_disordered.median()), 3))

print(summary.to_string(index=False))


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.5)
    ax.tick_params(width=1.5, length=4, labelsize=9)


def composition(ax):
    x = np.arange(len(GROUPS))
    bottom = np.zeros(len(GROUPS))
    for b in BINS:
        heights = []
        for g in GROUPS:
            n = int(summary.loc[(summary.group == g) & (summary.bin == b), "n"].iloc[0])
            total = int(summary.loc[summary.group == g, "n"].sum())
            heights.append(n / total)
        ax.bar(x, heights, bottom=bottom, color=BIN_COLOR[b], width=0.72, label=BIN_LABEL[b])
        bottom += np.array(heights)
    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABEL[g] for g in GROUPS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of proteins")
    ax.set_title("A  Who is in each class")
    style(ax)


def boxes(ax, column, ylabel, title, ylim):
    width = 0.24
    handles = []
    for gi, g in enumerate(GROUPS):
        data, pos = [], []
        for bi, b in enumerate(BINS):
            values = df.loc[(df.tax_group7 == g) & (df.panel_bin == b), column].dropna().to_numpy()
            if len(values) < 20:
                continue
            data.append(values)
            pos.append(bi + (gi - 1) * width)
        bp = ax.boxplot(
            data, positions=pos, widths=width * 0.92, showfliers=False, patch_artist=True,
            medianprops={"color": "black", "linewidth": 1.2},
            whiskerprops={"linewidth": 1.0}, capprops={"linewidth": 1.0},
            boxprops={"linewidth": 0.6},
        )
        for box in bp["boxes"]:
            box.set_facecolor(PALETTE[g])
            box.set_edgecolor("#222222")
            box.set_alpha(0.9)
        for item in bp["whiskers"] + bp["caps"]:
            item.set_color("#222222")
        handles.append(plt.Rectangle((0, 0), 1, 1, color=PALETTE[g], label=GROUP_LABEL[g]))
    ax.set_xticks(range(len(BINS)))
    ax.set_xticklabels([BIN_LABEL[b] for b in BINS])
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    style(ax)
    return handles


fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), dpi=160)
composition(axes[0])
handles = boxes(axes[1], "plddt_global", "Global pLDDT", "B  Confidence", (20, 100))
boxes(axes[2], "log10_neff", "log10(Neff + 1)", "C  Effective alignment depth", (0, 4.2))
axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="lower left")
bin_handles = [plt.Rectangle((0, 0), 1, 1, color=BIN_COLOR[b], label=BIN_LABEL[b]) for b in BINS]
axes[0].legend(handles=bin_handles, frameon=False, fontsize=8, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, -0.14))
fig.suptitle("Homolog class inside the 47 proteomes, not a search of all sequenced species", fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(OUT / "plddt_neff_by_panel_bin.png", bbox_inches="tight")
fig.savefig(OUT / "plddt_neff_by_panel_bin.pdf", bbox_inches="tight")
print("wrote", OUT / "plddt_neff_by_panel_bin.png")
