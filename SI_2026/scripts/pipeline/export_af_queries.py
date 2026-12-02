#!/usr/bin/env python3
"""Merged v6 47 proteomes + Swiss-Prot (fragments excluded) plus SIFTS in-PDB flags.

Writes a query table and a FASTA of distinct sequences. Leading ';' from mmCIF
is removed. No unobserved mask: these are not crystal structures.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE = Path("/path/to/server_data/afdb_v6")
META = Path("/path/to/server_data/sifts_accuracy/meta")
COLS = ["afdb_entry_id", "db_accession", "AAseq_one_letter_code", "plddt_global",
        "organism_scientific", "length", "proteome_tar", "tax_group6", "tax_group7",
        "template_ids", "template_chains", "n_templates"]


def load(name):
    df = pq.read_table(BASE / name, columns=COLS).to_pandas()
    fragmented = set(df.loc[~df.afdb_entry_id.fillna("").str.endswith("-F1"), "db_accession"])
    df = df[~df.db_accession.isin(fragmented)].copy()
    df["proteome"] = df.proteome_tar.fillna("").str.extract(r"_([A-Z0-9]+)_v6")[0]
    return df


def clean_seq(seq):
    seq = (seq or "").replace(";", "").replace(" ", "").replace("\n", "").upper()
    return seq


def main():
    out = Path("/path/to/server_data/template_esm")
    out.mkdir(parents=True, exist_ok=True)
    prot = load("AF2_48_proteomes_v6.parquet")
    sp = load("AF2_swissprot_v6.parquet")
    sp = sp[sp.tax_group6 != "Other"].copy()
    species = lambda s: s.fillna("").str.split().str[:2].str.join(" ")
    worms = set(species(prot.loc[prot.tax_group7 == "Parasitic Worms", "organism_scientific"]))
    sp["tax_group7"] = np.where(species(sp.organism_scientific).isin(worms),
                                "Parasitic Worms", sp.tax_group6)
    shared = set(prot.db_accession) & set(sp.db_accession)
    sp_only = sp[~sp.db_accession.isin(shared)]
    merged = pd.concat([prot, sp_only], ignore_index=True)
    merged["sequence"] = merged.AAseq_one_letter_code.map(clean_seq)
    merged = merged[merged.sequence.str.len() > 0].copy()
    print(f"merged {len(merged):,}", flush=True)

    accs = set(merged.db_accession)
    sifts = pd.read_csv(META / "pdb_chain_uniprot.tsv.gz", sep="\t", skiprows=1,
                        dtype=str, usecols=["PDB", "CHAIN", "SP_PRIMARY"])
    sifts = sifts[sifts.SP_PRIMARY.isin(accs)].copy()
    sifts["PDB"] = sifts.PDB.str.upper()
    sifts = sifts.drop_duplicates()
    sifts.to_csv(out / "sifts_self_chains.tsv", sep="\t", index=False)
    in_pdb = set(sifts.SP_PRIMARY)
    merged["in_pdb"] = merged.db_accession.isin(in_pdb)
    print(f"sifts chains {len(sifts):,}  accessions in pdb {merged.in_pdb.sum():,}", flush=True)

    uniq = {}
    seq_ids = []
    for seq in merged.sequence.tolist():
        if seq not in uniq:
            uniq[seq] = f"a{len(uniq):07d}"
        seq_ids.append(uniq[seq])
    merged["seq_id"] = seq_ids
    fasta = out / "af_queries.fasta"
    with fasta.open("w") as fh:
        for seq, sid in uniq.items():
            fh.write(f">{sid}\n{seq}\n")
    keep = ["db_accession", "seq_id", "sequence", "plddt_global", "tax_group7",
            "organism_scientific", "length", "n_templates", "in_pdb", "template_chains", "template_ids"]
    table = merged[keep].copy()
    for col in ("template_chains", "template_ids"):
        table[col] = table[col].map(lambda x: json.dumps(list(x) if x is not None else []))
    table.to_parquet(out / "af_queries.parquet", index=False)
    print(f"unique AF sequences {len(uniq):,}  fasta {fasta}", flush=True)


if __name__ == "__main__":
    main()
