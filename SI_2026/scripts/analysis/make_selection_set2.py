#!/usr/bin/env python3
"""Lay out sel3800 like campaign/selection_3800 (select_plants.py write_tables), plus the
taxonomy table the DR scripts read (figures/genera_set2/selected_with_taxonomy.tsv, same columns as genera_3800),
from set2/results/selected_accessions.tsv. Output: set2/upload/{selection_set2/..., genera_set2/...}."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
acc = pd.read_csv(HERE / "results/selected_accessions.tsv", sep="\t", dtype={"seq_id": str, "db_accession": str,
                                                                            "representative_accession": str})
up = HERE / "upload"
sel = up / "selection_set2"
sel.mkdir(parents=True, exist_ok=True)
acc.to_csv(sel / "selected_accessions.tsv", sep="\t", index=False)
seqs = acc.drop_duplicates("seq_id")
assert len(seqs) == 3800
seqs.to_csv(sel / "selected_sequences.tsv", sep="\t", index=False)
(sel / "selected_seq_ids.txt").write_text("\n".join(seqs.seq_id) + "\n")
(sel / "selected_af_ids.txt").write_text("\n".join(f"AF-{a}-F1" for a in seqs.representative_accession) + "\n")
for rnd, g in seqs.groupby("round"):
    d = sel / f"round_{int(rnd):03d}"
    d.mkdir(exist_ok=True)
    (d / "selected_seq_ids.txt").write_text("\n".join(g.sort_values("rank_in_round").seq_id) + "\n")
    (d / "done").write_text("done\n")
(sel / "SELECT_DONE").write_text(f"selected_sequences {len(seqs)}\nselected_accessions {len(acc)}\n"
                                 "revised sel3800: chosen against the baseline template pool (set2_selection_states.py)\n")
tax = up / "genera_set2"
tax.mkdir(parents=True, exist_ok=True)
org = seqs.organism_scientific.astype(str)
pd.DataFrame({"seq_id": seqs.seq_id, "representative_accession": seqs.representative_accession,
              "round": seqs["round"], "organism": org, "genus": org.str.split().str[0],
              "species": org.str.split().str[:2].str.join(" "), "plddt_global": seqs.plddt}).to_csv(
    tax / "selected_with_taxonomy.tsv", sep="\t", index=False)
print(f"selection_set2: {len(seqs)} sequences, {len(acc)} accessions, {seqs['round'].nunique()} rounds")
