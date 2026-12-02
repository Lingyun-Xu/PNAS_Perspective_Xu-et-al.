"""Map merged proteins to OpenProteinSet uniclust30 (UniClust30 2018_08) MSAs.

accession -> cluster representative (uniclust30_2018_08.tsv: rep<TAB>member)
representative -> numeric id (uniclust_uniprot_mapping.tsv.gz: id<TAB>accession) = zip folder id
numeric id -> MSA location (msa_ids.npy from index_zips.py)

Outputs cluster_map.tsv and queries_unmapped.fasta (proteins needing an MMseqs2 search).
"""
import gzip

import numpy as np
import pandas as pd

DIR = "/path/to/server_data/neff_v6/"
UC = DIR + "uniclust30_2018_08/"

prot = pd.read_csv(DIR + "merged_proteins.tsv", sep="\t",
                   usecols=["db_accession", "tax_group7", "source", "length", "sequence"])
want = set(prot.db_accession)

rep_of = {}
with open(UC + "uniclust30_2018_08.tsv") as fh:
    for line in fh:
        rep, member = line.rstrip("\n").split("\t")
        if member in want:
            rep_of[member] = rep
print("members found in UniClust30 2018_08:", len(rep_of), "of", len(want), flush=True)

reps = set(rep_of.values())
rep_id = {}
with gzip.open(DIR + "uniclust_uniprot_mapping.tsv.gz", "rt") as fh:
    for line in fh:
        nid, acc = line.rstrip("\n").split("\t")
        if acc in reps:
            rep_id[acc] = int(nid)
print("representatives with numeric id:", len(rep_id), "of", len(reps), flush=True)

ids = np.load(DIR + "msa_ids.npy")
comp = np.load(DIR + "msa_compsize.npy")
prot["representative"] = prot.db_accession.map(rep_of)
prot["rep_id"] = prot.representative.map(rep_id)
rid = prot.rep_id.fillna(-1).astype(np.int64).to_numpy()
pos = np.searchsorted(ids, np.maximum(rid, 0).astype(np.uint64))
pos = np.minimum(pos, len(ids) - 1)
prot["has_msa"] = (rid >= 0) & (ids[pos] == np.maximum(rid, 0).astype(np.uint64))
prot["how"] = np.where(~prot.has_msa, "unmapped",
                       np.where(prot.representative == prot.db_accession, "is_representative", "cluster_member"))

prot.drop(columns=["sequence"]).to_csv(DIR + "cluster_map.tsv", sep="\t", index=False)
need = np.unique(pos[prot.has_msa.to_numpy()])
print(f"\nproteins with an MSA: {prot.has_msa.sum():,} of {len(prot):,} ({prot.has_msa.mean():.1%})")
print(f"unique MSAs to fetch: {len(need):,}, compressed {comp[need].sum()/1e9:.1f} GB")
print(prot.how.value_counts().to_string())
print("\nfraction with MSA by group:\n", prot.groupby("tax_group7").has_msa.mean().round(3).to_string())
print("\nby source:\n", prot.groupby("source").has_msa.mean().round(3).to_string())

with open(DIR + "queries_unmapped.fasta", "w") as fh:
    for acc, seq in prot.loc[~prot.has_msa, ["db_accession", "sequence"]].itertuples(index=False):
        fh.write(f">{acc}\n{seq}\n")
print("unmapped queries written:", int((~prot.has_msa).sum()))
