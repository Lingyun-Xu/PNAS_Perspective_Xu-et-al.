#!/usr/bin/env python3
"""GenEra ages of the 3,800 proteins of sel3800 (FigS20 of Dataset S12).

GenEra assigns an age to each gene separately, so a protein aged in an earlier run keeps its age. The proteins of
sel3800 were aged in two runs with the same NCBI nr database (1 October 2026), DIAMOND 2.2.5 --sensitive, e-value
1e-5, --dbsize 437627338501 and genEra -n 2 -e 1e-5 -F false -y sensitive, classified with map_gene_ages.py:
  earlier runs   ages tables written by plot_sel3800_ages.py for earlier selections (rows of sel3800 proteins kept)
  new run        the proteins without an earlier age (plot_set2add_ages.py, the same script with paths changed)
pLDDT and AF2-style Neff are taken from Dataset S5 (merged_neff.parquet: plddt_global, AF2-style_Neff, AFDB v6),
falling back to the selection table for pLDDT; frac_disordered is the AIUPred fraction joined by plot_*_ages.py.

Usage: python set2_genera_ages.py <selected_accessions.tsv> <merged_neff.parquet> <out.csv> <new.csv> <earlier.csv>...
"""
import sys

import pandas as pd

COLS = ["species", "genus", "db_accession", "organism", "tax_group7", "phylostratum", "rank",
        "taxonomic_representativeness", "age_bin", "plddt_global", "AF2-style_Neff", "frac_disordered"]


def main(sel_path, neff_path, out_path, new_path, *earlier_paths):
    sel = pd.read_csv(sel_path, sep="\t", dtype={"representative_accession": str, "seq_id": str})
    sel = sel.drop_duplicates("seq_id")
    assert len(sel) == 3800, len(sel)
    reps = sel.representative_accession.tolist()
    new = pd.read_csv(new_path, dtype={"db_accession": str})
    parts, have = [], set()
    for path in earlier_paths:
        old = pd.read_csv(path, dtype={"db_accession": str})
        keep = old[old.db_accession.isin(reps) & ~old.db_accession.isin(have)]
        print(f"{path}: {len(keep)} of {len(old)} rows are sel3800 proteins", flush=True)
        parts.append(keep.assign(source="earlier"))
        have |= set(keep.db_accession)
    new = new[new.db_accession.isin(reps) & ~new.db_accession.isin(have)]
    print(f"{new_path}: {len(new)} new rows", flush=True)
    parts.append(new.assign(source="new"))
    ages = pd.concat(parts, ignore_index=True)
    assert ages.db_accession.is_unique and set(ages.db_accession) == set(reps), \
        (len(ages), len(set(reps) - set(ages.db_accession)))

    s10 = pd.read_parquet(neff_path, columns=["db_accession", "plddt_global", "AF2-style_Neff"])
    s10["db_accession"] = s10.db_accession.astype(str)
    s10 = s10.drop_duplicates("db_accession").set_index("db_accession")
    # earlier rows: values must agree with Dataset S5 where both exist
    early = ages[ages.source.eq("earlier")].set_index("db_accession")
    j = early.join(s10, rsuffix="_s10", how="inner")
    for c in ("plddt_global", "AF2-style_Neff"):
        if c in early.columns:
            both = j[c].notna() & j[f"{c}_s10"].notna()
            diff = (j.loc[both, c] - j.loc[both, f"{c}_s10"]).abs().max()
            print(f"earlier rows vs Dataset S5, {c}: {int(both.sum())} compared, max |diff| {diff:.4g}", flush=True)
            assert both.sum() == 0 or diff < 1e-3
    ages["plddt_global"] = ages.db_accession.map(s10.plddt_global).fillna(ages.get("plddt_global"))
    ages["plddt_global"] = ages.plddt_global.fillna(ages.db_accession.map(sel.set_index("representative_accession").plddt))
    ages["AF2-style_Neff"] = ages.db_accession.map(s10["AF2-style_Neff"])
    ages["tax_group7"] = ages.tax_group7.fillna("Viridiplantae") if "tax_group7" in ages else "Viridiplantae"
    order = {acc: i for i, acc in enumerate(reps)}
    ages = ages.sort_values("db_accession", key=lambda s: s.map(order))
    ages[COLS].to_csv(out_path, index=False)
    print(f"wrote {out_path}: {len(ages)} rows; pLDDT {ages.plddt_global.notna().sum()}, "
          f"AF2-style Neff {ages['AF2-style_Neff'].notna().sum()}, disorder {ages.frac_disordered.notna().sum()}", flush=True)
    print(ages.age_bin.value_counts().to_string(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
