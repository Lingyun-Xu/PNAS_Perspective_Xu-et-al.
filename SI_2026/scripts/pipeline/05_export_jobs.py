"""Export the 12,222 SIFTS-primary proteome jobs plus a 20-protein mapping pilot."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/path/to/server_data/sifts_accuracy")
AF = Path("/path/to/server_data/afdb_v6")
ORDER7 = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Parasitic Worms", "Viridiplantae"]
N_EXPECT = 12222
COLS = ["afdb_entry_id", "db_accession", "proteome_tar", "plddt_global", "uniprot_start",
        "length", "organism_scientific"]


def main():
    best = pd.read_csv(ROOT / "counts/best_chain_primary.tsv", sep="\t", dtype=str)
    best = best[best.set == "proteome"].copy()
    for c in ("n_obs", "n_mapped", "id_frac", "res_num", "sp_min", "sp_max"):
        if c in best.columns:
            best[c] = pd.to_numeric(best[c], errors="coerce")
    af = pq.read_table(AF / "AF2_48_proteomes_v6.parquet", columns=COLS).to_pandas()
    af = af[af.afdb_entry_id.str.endswith("-F1")].drop_duplicates("db_accession")
    jobs = best.merge(af, on="db_accession", how="left", validate="one_to_one")
    miss = jobs.afdb_entry_id.isna().sum()
    if miss:
        raise SystemExit(f"missing parquet join for {miss} accessions")
    jobs["uniprot_start"] = pd.to_numeric(jobs.uniprot_start, errors="coerce").fillna(1).astype(int)
    jobs["plddt_global"] = pd.to_numeric(jobs.plddt_global, errors="coerce")
    jobs["length"] = pd.to_numeric(jobs.length, errors="coerce")
    if len(jobs) != N_EXPECT:
        print(f"WARNING: expected {N_EXPECT} proteome rows, got {len(jobs)}", flush=True)
    keep = ["db_accession", "afdb_entry_id", "proteome_tar", "proteome", "organism_scientific",
            "tax_group6", "tax_group7", "PDB", "CHAIN", "n_obs", "n_mapped", "sp_min", "sp_max",
            "id_frac", "emethod", "method", "res_num", "plddt_global", "uniprot_start", "length"]
    keep = [c for c in keep if c in jobs.columns]
    jobs = jobs[keep].sort_values(["tax_group7", "db_accession"])
    jobs.to_csv(ROOT / "jobs.tsv", sep="\t", index=False)
    print(f"jobs.tsv {len(jobs):,} proteins, {jobs.PDB.nunique():,} unique PDB, "
          f"{int((jobs.emethod == 'EM').sum()):,} cryo-EM proteins", flush=True)
    print(jobs.tax_group7.value_counts().reindex(ORDER7).to_string(), flush=True)

    rng = np.random.default_rng(6)
    rows = []
    for g in ORDER7:
        sub = jobs[jobs.tax_group7 == g]
        n = 2 if g in ("Archaea", "Parasitic Worms") else 3
        n = min(n, len(sub))
        em = sub[sub.emethod == "EM"]
        xr = sub[sub.emethod != "EM"]
        take = []
        if len(em) and n > 1:
            take.append(em.sample(1, random_state=int(rng.integers(1e9))))
            n_rest = n - 1
            pool = xr if len(xr) >= n_rest else sub
            take.append(pool.sample(n_rest, random_state=int(rng.integers(1e9))))
        else:
            take.append(sub.sample(n, random_state=int(rng.integers(1e9))))
        rows.append(pd.concat(take, ignore_index=True))
    pilot = pd.concat(rows, ignore_index=True).drop_duplicates("db_accession")
    if len(pilot) < 20:
        extra = jobs[~jobs.db_accession.isin(set(pilot.db_accession))]
        need = 20 - len(pilot)
        if len(extra):
            pilot = pd.concat([pilot, extra.sample(min(need, len(extra)), random_state=6)],
                              ignore_index=True)
    pilot = pilot.head(20)
    pilot.to_csv(ROOT / "jobs_pilot.tsv", sep="\t", index=False)
    print(f"jobs_pilot.tsv {len(pilot)} proteins\n{pilot[['tax_group7','PDB','CHAIN','emethod','n_obs']].to_string(index=False)}",
          flush=True)


if __name__ == "__main__":
    main()
