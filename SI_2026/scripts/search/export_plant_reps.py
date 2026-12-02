#!/usr/bin/env python3
"""List the 25,688 Viridiplantae UniClust30 representatives and their alignment files."""
import os
from pathlib import Path

import pandas as pd

OUT = Path("/path/to/server_data/neff_rep_plants")
OUT.mkdir(parents=True, exist_ok=True)
table = pd.read_parquet(
    "/path/to/server_data/neff_v6/merged_neff.parquet",
    columns=["db_accession", "rep_id", "afdb_entry_id", "tax_group7", "how", "neff"],
)
reps = table[
    (table.tax_group7 == "Viridiplantae")
    & (table.how == "is_representative")
    & table.neff.notna()
].drop_duplicates("db_accession")
if len(reps) < 25000:
    raise SystemExit(f"only {len(reps)} representatives")
reps = reps.sort_values("db_accession")
reps[["db_accession", "rep_id", "afdb_entry_id"]].to_csv(OUT / "reps.tsv", sep="\t", index=False)
missing = 0
with (OUT / "files.txt").open("w") as handle:
    for cid in reps.rep_id.astype("int64"):
        rel = f"a3m/{cid % 1000:03d}/{cid}.deflate"
        if not os.path.isfile("/path/to/server_data/neff_v6/" + rel):
            missing += 1
        handle.write(rel + "\n")
print(f"representatives {len(reps):,} missing_files {missing}", flush=True)
if missing > 500:
    raise SystemExit("too many alignment files are missing")
