#!/usr/bin/env python3
"""Write remaining Viridiplantae accessions for Foldseek queries."""
from pathlib import Path

import pandas as pd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
OUT = ROOT / "campaign" / "foldseek" / "remain_accessions.txt"


def main():
    queries = pd.read_parquet(
        ROOT / "af_queries.parquet",
        columns=["db_accession", "tax_group7", "in_pdb"],
    )
    plants = queries[(queries.tax_group7 == "Viridiplantae") & (~queries.in_pdb)].copy()
    plants["db_accession"] = plants.db_accession.astype(str)
    sel = set(
        pd.read_csv(ROOT / "campaign" / "selection_3800" / "selected_accessions.tsv", sep="\t")
        .db_accession.astype(str)
    )
    remain = plants[~plants.db_accession.isin(sel)].db_accession.drop_duplicates().sort_values()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(remain.tolist()) + "\n")
    print(f"remain_accessions {len(remain):,} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
