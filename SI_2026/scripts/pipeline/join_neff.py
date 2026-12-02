"""Join OpenProteinSet Neff to the merged 47 proteomes + Swiss-Prot proteins.

Mode --mmseqs-ids: turn MMseqs2 hits of unmapped proteins into MSA ids (best hit by bit score among
representatives that have an MSA) and write ids_mmseqs.txt + mmseqs_assign.tsv.
Mode --join: write merged_neff.tsv / .parquet with one row per protein.

Per protein: how = is_representative | cluster_member | mmseqs (homolog's cluster MSA) | none;
neff / neff_per_len / n_sequences are those of the representative's MSA (Neff/len uses the MSA query
length, as in the 2024 analysis).
"""
import argparse
import gzip

import numpy as np
import pandas as pd

DIR = "/path/to/server_data/neff_v6/"


def mmseqs_ids():
    hits = pd.read_csv(DIR + "mmseqs_hits.m8", sep="\t", header=None,
                       names=["query", "target", "pident", "qcov", "tcov", "evalue", "bits", "qlen", "tlen"])
    hits["target_acc"] = hits.target.str.split("|").str[1].fillna(hits.target)
    want = set(hits.target_acc)
    acc_id = {}
    with gzip.open(DIR + "uniclust_uniprot_mapping.tsv.gz", "rt") as fh:
        for line in fh:
            nid, acc = line.rstrip("\n").split("\t")
            if acc in want:
                acc_id[acc] = int(nid)
    ids = np.load(DIR + "msa_ids.npy")
    hits["rep_id"] = hits.target_acc.map(acc_id)
    rid = hits.rep_id.fillna(0).astype(np.uint64).to_numpy()
    pos = np.minimum(np.searchsorted(ids, rid), len(ids) - 1)
    hits = hits[hits.rep_id.notna() & (ids[pos] == rid)]
    best = hits.sort_values(["query", "bits"], ascending=[True, False]).drop_duplicates("query")
    best = best.rename(columns={"query": "db_accession", "target_acc": "representative"})
    best[["db_accession", "representative", "rep_id", "pident", "qcov", "tcov", "evalue", "bits"]].to_csv(
        DIR + "mmseqs_assign.tsv", sep="\t", index=False)
    best.rep_id.astype("int64").drop_duplicates().to_csv(DIR + "ids_mmseqs.txt", index=False, header=False)
    print(f"queries with a usable hit: {len(best):,}; new MSA ids: {best.rep_id.nunique():,}")
    print("pident quantiles:", best.pident.quantile([0.1, 0.5, 0.9]).round(1).tolist())


def join():
    m = pd.read_csv(DIR + "cluster_map.tsv", sep="\t")
    prot = pd.read_csv(DIR + "merged_proteins.tsv", sep="\t", usecols=["db_accession", "afdb_entry_id",
                       "plddt_global", "msa_raw_depth"])
    m = m.merge(prot, on="db_accession")
    m["pident"] = np.where(m.has_msa, np.where(m.how == "is_representative", 100.0, np.nan), np.nan)
    try:
        a = pd.read_csv(DIR + "mmseqs_assign.tsv", sep="\t").set_index("db_accession")
        sel = ~m.has_msa & m.db_accession.isin(a.index)
        m.loc[sel, "representative"] = m.loc[sel, "db_accession"].map(a.representative)
        m.loc[sel, "rep_id"] = m.loc[sel, "db_accession"].map(a.rep_id)
        m.loc[sel, "pident"] = m.loc[sel, "db_accession"].map(a.pident)
        m.loc[sel, "qcov"] = m.loc[sel, "db_accession"].map(a.qcov)
        m.loc[sel, "how"] = "mmseqs"
    except FileNotFoundError:
        print("no mmseqs_assign.tsv; joining mapped proteins only")
    m.loc[m.how == "unmapped", "how"] = "none"

    n = pd.read_csv(DIR + "neff_by_cluster.tsv", sep="\t", dtype={"status": str})
    n = n[n.status.isin(["ok", "ok_cpu"])].drop_duplicates("rep_id")
    n["rep_id"] = n.rep_id.astype("int64")
    m["rep_id"] = m.rep_id.astype("Int64")
    m = m.merge(n[["rep_id", "neff", "neff_per_len", "n_sequences", "query_length"]], on="rep_id", how="left")
    m.to_csv(DIR + "merged_neff.tsv", sep="\t", index=False)
    m.to_parquet(DIR + "merged_neff.parquet", index=False)
    print(f"proteins {len(m):,}; with Neff {m.neff.notna().sum():,} ({m.neff.notna().mean():.1%})")
    print(m.groupby("how").neff.agg(["size", lambda s: s.notna().mean()]).round(3).to_string())
    print(m.groupby("tax_group7").neff.apply(lambda s: s.notna().mean()).round(3).to_string())
    print(m.groupby("tax_group7").neff_per_len.median().round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmseqs-ids", action="store_true")
    ap.add_argument("--join", action="store_true")
    args = ap.parse_args()
    if args.mmseqs_ids:
        mmseqs_ids()
    if args.join:
        join()
