#!/usr/bin/env python3
"""Dataset of the 3,800 AI-selected plant proteins (sel3800; Excel, README and data sheets).

sel3800 was selected against the baseline template pool (the September 2026 PDB without pdb3825), 38 rounds x 100.
Columns and README as the earlier version of this dataset; inputs: the selection with taxonomy (selected_with_taxonomy.tsv),
the UniProt annotation (annotate_*_uniprot.py), the Pfam summary (summarize_pfam_*.py) and the GenEra ages with
AF2-style Neff and AIUPred disordered fraction (FigS20 of Dataset S12, set2_genera_ages.py).
Usage: python set2_build_dataset_s2.py <campaign figures folder> <sel3800_genera_ages.csv> <out .xlsx> <dataset number>
"""
import sys
from pathlib import Path

import pandas as pd


def main(fig, ages_path, out, num):
    fig = Path(fig)
    sel = pd.read_csv(fig / "genera_set2" / "selected_with_taxonomy.tsv", sep="\t")
    sel = sel.rename(columns={"representative_accession": "uniprot_accession", "round": "selection_round",
                              "plddt_global": "afdb_v6_global_plddt"})
    sel["selection_round"] = sel["selection_round"] + 1
    sel["afdb_id"] = "AF-" + sel["uniprot_accession"].astype(str) + "-F1"
    a = pd.read_csv(fig / "annotation_set2" / "selection_set2_annotated.tsv", sep="\t")
    acc = "accession"
    keep = [c for c in a.columns if c != acc and (("name" in c.lower() and "organism" not in c.lower()) or c in (
        "uncharacterized", "poorly_characterized", "has_interpro", "has_function_cc", "reviewed", "annotation_score"))]
    a = a[[acc] + keep].drop_duplicates(acc).rename(columns={acc: "uniprot_accession"})
    sel = sel.merge(a, on="uniprot_accession", how="left")
    p = pd.read_csv(fig / "pfam_set2" / "selection_set2_pfam.tsv", sep="\t")[
        ["seq_id", "n_domain_hits", "n_unique_pfam", "best_pfam", "best_name"]]
    p = p.rename(columns={"n_domain_hits": "pfam_domain_hits", "n_unique_pfam": "pfam_unique_families",
                          "best_pfam": "pfam_best_accession", "best_name": "pfam_best_family"})
    sel = sel.merge(p.drop_duplicates("seq_id"), on="seq_id", how="left")
    g = pd.read_csv(ages_path)[["db_accession", "phylostratum", "taxonomic_representativeness", "age_bin",
                                "AF2-style_Neff", "frac_disordered"]]
    g = g.rename(columns={"db_accession": "uniprot_accession", "age_bin": "genera_age_bin",
                          "phylostratum": "genera_phylostratum", "frac_disordered": "aiupred_disordered_fraction"})
    sel = sel.merge(g.drop_duplicates("uniprot_accession"), on="uniprot_accession", how="left")
    assert len(sel) == 3800 and sel.seq_id.is_unique and sel.genera_age_bin.notna().all()
    notes = [
        f"Dataset S{num}. AI-guided selection sel3800 (38 rounds x 100).",
        "Candidate pool: 182,501 Viridiplantae proteins of the merged AFDB v6 set without a SIFTS-mapped PDB chain "
        "(179,596 unique sequences; one accession per sequence, lowest pLDDT).",
        "Template pool: ESM-2 650M embeddings of the 182,998 unique PDB protein sequences released to 30 Sep 2026 without "
        "pdb3825 (the 3,825 plant sequences first released after 3 Feb 2021; baseline template pool), plus the proteins "
        "selected in earlier rounds.",
        "Score per round: (L2-normalized nearest-library distance x 100) / (L2-normalized mean distance to the remaining "
        "pool x pLDDT); both distances are updated after every round.",
        "Columns: AFDB v6 sequence id, UniProt accession, selection round, organism, genus, species, AFDB v6 global pLDDT, AFDB id;",
        "UniProt annotation (protein name, uncharacterized / poorly characterized flags, InterPro, function comment, reviewed, "
        "annotation score; Oct-Nov 2026);",
        "GenEra phylostratum, taxonomic representativeness and age bin (all_life / eukaryotes / kingdom_only / family_or_genus / "
        "flagged); AF2-style Neff (OpenProteinSet UniClust30 alignments; SI Section 1); AIUPred disordered fraction.",
    ]
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        pd.DataFrame({"README": notes}).to_excel(xw, sheet_name="README", index=False)
        sel.to_excel(xw, sheet_name="data", index=False)
    print("wrote", out, sel.shape, list(sel.columns))
    print(sel.organism.value_counts().head(6).to_string())
    print(sel.genera_age_bin.value_counts().to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
