#!/usr/bin/env python3
"""One row per canonical 47-proteome protein, with the ESM Atlas sequence hash.

A protein modeled as fragments (any afdb_entry_id not ending in -F1) is dropped
entirely, same rule as the pLDDT density plots. The hash is MD5 of the uppercase
letters in the modeled sequence.
"""
import hashlib
import re
from pathlib import Path

import pyarrow.parquet as pq

SRC = Path("/path/to/server_data/afdb_v6/AF2_48_proteomes_v6.parquet")
OUT = Path("/path/to/server_data/esm_atlas_plddt/hashes.tsv")
COLS = ["afdb_entry_id", "db_accession", "AAseq_one_letter_code", "plddt_global",
        "tax_group7", "proteome_tar"]
NONLETTER = re.compile(r"[^A-Za-z]")


def letters(seq):
    return NONLETTER.sub("", seq or "").upper()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pq.read_table(SRC, columns=COLS).to_pandas()
    fragmented = set(df.loc[~df.afdb_entry_id.fillna("").str.endswith("-F1"), "db_accession"])
    df = df[~df.db_accession.isin(fragmented)].copy()
    df = df[df.afdb_entry_id.fillna("").str.endswith("-F1")]
    df = df.drop_duplicates("db_accession")
    cleaned = df.AAseq_one_letter_code.map(letters)
    changed = int((cleaned != df.AAseq_one_letter_code.fillna("").str.upper().str.replace(" ", "", regex=False)).sum())
    df["sequence_hash"] = cleaned.map(lambda s: hashlib.md5(s.encode("ascii")).hexdigest() if s else "")
    df = df[df.sequence_hash != ""]
    df["seq_len"] = cleaned.str.len()
    keep = ["db_accession", "afdb_entry_id", "tax_group7", "proteome_tar", "plddt_global",
            "seq_len", "sequence_hash"]
    tmp = OUT.with_suffix(".tsv.part")
    df[keep].to_csv(tmp, sep="\t", index=False)
    tmp.replace(OUT)
    print(f"proteins {len(df):,}  sequences_edited {changed:,}  -> {OUT}", flush=True)
    print(df.tax_group7.value_counts(dropna=False).to_string(), flush=True)


if __name__ == "__main__":
    main()
