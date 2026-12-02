#!/usr/bin/env python3
"""Unique protein PDB ids from pdb_seqres.txt.gz. The file is an id list, not the embed text."""
import gzip
import sys
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "/path/to/server_data/sifts_accuracy/meta/pdb_seqres.txt.gz")
dst = Path(sys.argv[2] if len(sys.argv) > 2 else "/path/to/server_data/template_esm/protein_pdb_ids.txt")
dst.parent.mkdir(parents=True, exist_ok=True)
ids = set()
n_prot = n_na = 0
with gzip.open(src, "rt") as fh:
    for line in fh:
        if not line.startswith(">"):
            continue
        header = line[1:]
        chain = header.split()[0]
        pdb = chain.split("_")[0].upper()
        if " mol:protein " in header or header.startswith(chain + " mol:protein"):
            ids.add(pdb)
            n_prot += 1
        elif " mol:na " in header:
            n_na += 1
tmp = dst.with_suffix(".txt.part")
with tmp.open("w") as out:
    for pdb in sorted(ids):
        out.write(pdb + "\n")
tmp.replace(dst)
print(f"protein chains {n_prot:,}  na chains {n_na:,}  unique protein PDB ids {len(ids):,}  -> {dst}")
