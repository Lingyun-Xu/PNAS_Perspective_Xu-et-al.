"""Write the merged 47 proteomes + Swiss-Prot protein list (991,829 proteins) for the Neff pipeline."""
import sys

import pyarrow.parquet as pq

sys.path.insert(0, "/path/to/server_data/afdb_v6/scripts")
from plot_merged_7groups import build_merged  # noqa: E402
from plot_plddt_density import BASE  # noqa: E402

OUT = "/path/to/server_data/neff_v6/merged_proteins.tsv"

df = build_merged(verbose=False)
seqs = {}
for name in ("AF2_48_proteomes_v6.parquet", "AF2_swissprot_v6.parquet"):
    t = pq.read_table(BASE / name, columns=["afdb_entry_id", "AAseq_one_letter_code"]).to_pandas()
    seqs.update(zip(t.afdb_entry_id, t.AAseq_one_letter_code))
df["sequence"] = df.afdb_entry_id.map(seqs)
cols = ["db_accession", "afdb_entry_id", "length", "tax_group7", "source", "plddt_global", "msa_raw_depth", "sequence"]
df[cols].to_csv(OUT, sep="\t", index=False)
print("proteins", len(df), "unique accessions", df.db_accession.nunique(),
      "missing sequence", int(df.sequence.isna().sum()),
      "length mismatch", int((df.sequence.str.len() != df.length).sum()))
