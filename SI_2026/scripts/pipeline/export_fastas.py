#!/usr/bin/env python3
"""Canonical 47-proteome FASTA, one file per proteome, for eggNOG-mapper."""
from pathlib import Path

import pyarrow.parquet as pq

SRC = Path("/path/to/server_data/afdb_v6/AF2_48_proteomes_v6.parquet")
OUT = Path("/path/to/server_data/conservation/fastas")
COLS = ["afdb_entry_id", "db_accession", "AAseq_one_letter_code", "ncbi_taxonomy_id",
        "proteome_tar", "tax_group7", "plddt_global", "organism_scientific"]


def clean(seq):
    return "".join((seq or "").split()).replace(";", "").upper()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pq.read_table(SRC, columns=COLS).to_pandas()
    fragmented = set(df.loc[~df.afdb_entry_id.fillna("").str.endswith("-F1"), "db_accession"])
    df = df[~df.db_accession.isin(fragmented) & df.afdb_entry_id.fillna("").str.endswith("-F1")]
    df = df.drop_duplicates("db_accession")
    df["sequence"] = df.AAseq_one_letter_code.map(clean)
    df = df[df.sequence.str.len() > 0]
    df["proteome"] = df.proteome_tar.fillna("").str.extract(r"_([A-Z0-9]+)_v6")[0]
    meta = OUT.parent / "query_meta.tsv"
    df[["db_accession", "proteome", "ncbi_taxonomy_id", "tax_group7", "plddt_global",
        "organism_scientific"]].to_csv(meta, sep="\t", index=False)
    nfiles = 0
    for proteome, sub in df.groupby("proteome"):
        path = OUT / f"{proteome}.fa"
        with path.open("w") as fh:
            for acc, seq in zip(sub.db_accession, sub.sequence):
                fh.write(f">{acc}\n{seq}\n")
        nfiles += 1
    print(f"proteins {len(df):,}  proteomes {nfiles}  meta {meta}", flush=True)


if __name__ == "__main__":
    main()
