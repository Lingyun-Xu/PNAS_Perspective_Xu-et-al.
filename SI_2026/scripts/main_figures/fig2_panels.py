#!/usr/bin/env python3
"""Main-text Fig. 2a and 2b redrawn with current data, reusing the donut-chart code of the original figure notebook
(workstation GEO_dataset/Fig2_Pie_chart.ipynb, cells 116 and 121; colours of that notebook; no labels or legend).
  a  UniProtKB entries by taxonomy, release 2026_03 (UniProt REST API counts, fetch_uniprot_taxonomy.py). The figure's
     earlier Mammalia slice is split into Homo and Other Mammalia, as in panel b, so that one colour means one group.
  b  Unique protein sequences of the September 2026 PDB (the 186,823-sequence reference library of the SI: unique
     protein sequences of chains released up to 30 September 2026, pdb_chain_map.parquet), classified by the NCBI
     lineage of their source organism (NCBI Taxonomy, 6 October 2026: names.dmp, nodes.dmp, merged.dmp). A sequence
     found under several organisms takes its most frequent one.
Categories (both panels): Bacteria, Archaea, Viruses, Fungi, Viridiplantae, Insecta, Homo (genus Homo), Other
Mammalia, Other Vertebrata, Other(s) (all other eukaryotes incl. Nematoda, synthetic constructs, unclassified).
Usage: python fig2_panels.py <uniprot counts json> <pdb_chain_map.parquet> <taxdump dir> <output dir>"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

UNI, CHAINS, TAX, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
STATS, DATA = OUT.parent / "statistics", OUT.parent / "data"      # the figure folder keeps only images
STATS.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
COLORS = {"Bacteria": "#A8DAF6", "Homo": "#F0AC34", "Other Mammalia": "#E05D4F", "Viruses": "#675FA5",
          "Other": "#AAABAB", "Fungi": "#AB8B39", "Archaea": "#E3E035", "Viridiplantae": "#7AB94C",
          "Other Vertebrata": "#ECA9BA", "Insecta": "#3C89B3"}
RANKED = [(9605, "Homo"), (40674, "Other Mammalia"), (7742, "Other Vertebrata"), (50557, "Insecta"),
          (33090, "Viridiplantae"), (4751, "Fungi"), (2, "Bacteria"), (2157, "Archaea"), (10239, "Viruses")]


def donut(counts, out_name):
    """cells 116/121: donut chart sorted by share, white wedge edges, white centre. Unlabelled version (no legend) and
    labelled version (the notebook's legend, 'Superkingdoms', with the share of each slice added to its label;
    bbox_inches='tight' so that the legend outside the axes is kept)"""
    df = pd.DataFrame(list(counts.items()), columns=["Superkingdom", "Entry_Number"])
    df["percentage"] = df["Entry_Number"] / df["Entry_Number"].sum() * 100
    df = df.sort_values(by="percentage", ascending=False).reset_index(drop=True)
    color_list = [COLORS[s] for s in df["Superkingdom"]]
    for labeled in (False, True):
        fig, ax = plt.subplots(dpi=700)
        wedges, texts = ax.pie(df["percentage"], startangle=360, colors=color_list,
                               wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2))
        centre_circle = plt.Circle((0, 0), 0.30, fc="white")
        fig.gca().add_artist(centre_circle)
        ax.axis("equal")
        if labeled:
            ax.legend(wedges, [f"{s} ({p:.1f}%)" for s, p in zip(df["Superkingdom"], df["percentage"])],
                      title="Superkingdoms", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
            plt.savefig(OUT / out_name.replace(".png", "_labeled.png"), dpi=700, bbox_inches="tight")
        else:
            plt.savefig(OUT / out_name, dpi=700)
        plt.close(fig)
    df.to_csv(STATS / out_name.replace(".png", "_counts.tsv"), sep="\t", index=False)
    print(out_name, "\n" + df.round(3).to_string(index=False), flush=True)
    return df


# ---------------------------------------------------------------- a
u = json.load(open(UNI))
c = u["counts"]
four = c["Archaea"] + c["Bacteria"] + c["Eukaryota"] + c["Viruses"]
a = {"Bacteria": c["Bacteria"], "Archaea": c["Archaea"], "Viruses": c["Viruses"], "Fungi": c["Fungi"],
     "Viridiplantae": c["Viridiplantae"], "Insecta": c["Insecta"], "Homo": c["Homo"],
     "Other Mammalia": c["Mammalia"] - c["Homo"], "Other Vertebrata": c["Vertebrata"] - c["Mammalia"],
     "Other": (c["Eukaryota"] - c["Fungi"] - c["Insecta"] - c["Nematoda"] - c["Vertebrata"] - c["Viridiplantae"])
              + c["Nematoda"] + (c["all"] - four)}
assert sum(a.values()) == c["all"]
print("UniProtKB release", u["release"], u["release_date"], "entries", c["all"], flush=True)
donut(a, "Fig2a_UniProtKB.png")

# ---------------------------------------------------------------- b: PDB unique sequences by source organism
ch = pd.read_parquet(CHAINS, columns=["embed_id", "source_organism", "polymer_type", "initial_release_date"])
print("chains", len(ch), "polymer types", ch.polymer_type.value_counts(dropna=False).to_dict(), flush=True)
day = pd.to_datetime(ch.initial_release_date.astype(str).str[:10], errors="coerce")
prot = ch[ch.polymer_type.astype(str).str.contains("protein", case=False, na=False) & (day <= "2026-09-30")]
prot = prot[prot.embed_id.notna()]
print("protein chains released by 30 Sep 2026", len(prot), "unique sequences", prot.embed_id.nunique(), flush=True)
org = prot.source_organism.fillna("").astype(str).str.strip()
prot = prot.assign(org=org)
named = prot[prot.org != ""]
top = named.groupby("embed_id").org.agg(lambda s: Counter(s).most_common(1)[0][0])
n_seq = prot.embed_id.nunique()

names = {}
with open(TAX / "names.dmp", encoding="utf8") as fh:
    for line in fh:
        f = line.rstrip("\t|\n").split("\t|\t")
        key = f[1].strip().lower()
        if f[3] == "scientific name" or key not in names:
            names[key] = int(f[0])
parent = {}
with open(TAX / "nodes.dmp", encoding="utf8") as fh:
    for line in fh:
        f = line.split("\t|\t")
        parent[int(f[0])] = int(f[1])
merged = {}
with open(TAX / "merged.dmp", encoding="utf8") as fh:
    for line in fh:
        f = line.rstrip("\t|\n").split("\t|\t")
        merged[int(f[0])] = int(f[1])


def taxid_of(name):
    """exact name (any NCBI name class); then without square brackets or a leading 'Candidatus'; then dropping
    trailing strain/serotype words one at a time"""
    variants = [name, name.replace("[", "").replace("]", ""), re.sub(r"^Candidatus ", "", name)]
    for v in variants:
        t = names.get(v.strip().lower())
        if t is not None:
            return merged.get(t, t), True
    for v in variants:
        words = re.sub(r"\s+", " ", v.replace("(", " ").replace(")", " ")).strip().split(" ")
        for k in range(len(words) - 1, 0, -1):
            t = names.get(" ".join(words[:k]).lower())
            if t is not None:
                return merged.get(t, t), False
    return None, False


def category(tid):
    seen = set()
    while tid not in seen:
        seen.add(tid)
        for anc, cat in RANKED:
            if tid == anc:
                return cat
        if tid == 1 or tid not in parent:
            break
        tid = parent[tid]
    return "Other"


rows = []
for name in top.unique():
    tid, exact = taxid_of(name)
    rows.append({"source_organism": name, "taxid": tid, "exact_name_match": exact,
                 "category": category(tid) if tid is not None else "Other"})
mp = pd.DataFrame(rows).set_index("source_organism")
seq = pd.DataFrame({"embed_id": top.index, "source_organism": top.values})
seq = seq.join(mp, on="source_organism")
unmapped = seq[seq.taxid.isna()]
print("sequences with a source organism", len(seq), "of", n_seq, "| organisms", len(mp), "| matched exactly",
      int(mp.exact_name_match.sum()), "| matched after trimming", int((mp.taxid.notna() & ~mp.exact_name_match).sum()),
      "| unmatched organisms", int(mp.taxid.isna().sum()), "(sequences", len(unmapped), ")", flush=True)
mp.reset_index().to_csv(DATA / "Fig2b_source_organism_mapping.tsv", sep="\t", index=False)
seq.to_csv(DATA / "Fig2b_pdb_unique_sequences.tsv.gz", sep="\t", index=False)
b = seq.category.value_counts().to_dict()
b["Other"] = b.get("Other", 0)
b = {k: int(b.get(k, 0)) for k in COLORS}
donut({k: v for k, v in b.items() if v > 0}, "Fig2b_PDB.png")
print("unmatched organisms (top 15):", unmapped.source_organism.value_counts().head(15).to_dict(), flush=True)
json.dump({"pdb_unique_sequences": int(n_seq), "with_source_organism": int(len(seq)),
           "unmatched_sequences": int(len(unmapped)), "uniprot_release": u["release"],
           "uniprot_release_date": u["release_date"], "uniprot_entries": c["all"]},
          open(STATS / "Fig2_summary.json", "w"), indent=1)
