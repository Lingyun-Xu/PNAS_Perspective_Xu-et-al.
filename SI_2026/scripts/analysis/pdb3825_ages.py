#!/usr/bin/env python3
"""Gene-age bins for pdb3825 from the GenEra outputs, with the same binning as sel3800
(map_gene_ages.classify; flagged genes and taxonomic representativeness <= 30 excluded from the bins).
Reads whichever species have finished in /path/to/server_data/genEra/pdb3825_matched and pdb3825_rest.
Writes /path/to/server_data/pdb3825/pdb3825_genera_ages.tsv (one row per query: UniProt accession or pdb_<embed id>).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/path/to/server_data/genEra/scripts")
import map_gene_ages as mga  # noqa: E402

GENERA = Path("/path/to/server_data/genEra")
OUT = Path("/path/to/server_data/pdb3825/pdb3825_genera_ages.tsv")


def main():
    parent, rank, names = mga.load_taxdump(GENERA / "taxdump")
    frames = []
    for campaign in ("pdb3825_matched", "pdb3825_rest"):
        root = GENERA / campaign
        if not (root / "species_ids.tsv").exists():
            continue
        ids = pd.read_csv(root / "species_ids.tsv", sep="\t", dtype={"db_accession": str})
        tax = ids.groupby("species").taxid.first()
        org = ids.groupby("species").organism.first()
        for path in sorted((root / "out").glob("*/*_gene_ages.tsv")):
            species = path.parent.name
            if not (root / "out" / f"{species}.done").exists():
                continue
            t = pd.read_csv(path, sep="\t", header=None, comment="#",
                            names=["query_id", "phylostratum", "rank", "taxonomic_representativeness"])
            t = t[~t.query_id.astype(str).str.startswith("#")].copy()
            t["species"], t["campaign"] = species, campaign
            t["taxid"], t["organism"] = int(tax[species]), org[species]
            frames.append(t)
    if not frames:
        raise SystemExit("no finished GenEra species yet")
    ages = pd.concat(frames, ignore_index=True)
    bins = [mga.classify(s, r, int(t), parent, rank, names)
            for s, r, t in zip(ages.phylostratum, ages.taxonomic_representativeness, ages.taxid)]
    ages["age_bin"] = [b[0] for b in bins]
    ages["age_taxid"] = [b[1] for b in bins]
    ages.to_csv(OUT, sep="\t", index=False)
    print(f"wrote {OUT}: {len(ages):,} queries, {ages.species.nunique()} species")
    print(ages.groupby("campaign").age_bin.value_counts().to_string())


if __name__ == "__main__":
    main()
