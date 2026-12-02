#!/usr/bin/env python3
"""Family-size and distance measures of the compared sets with sel3800.

Same measures, targets and options as pdb3825/family_metrics.py (MMseqs2 homologs among the 182,286 unique
Viridiplantae sequences of the merged AFDB v6 set; mean ESM-2 distance to them; neighbours within 1.0/1.5/2.0),
plus, from the same distances, d_nearest_plant (distance to the closest other plant sequence) and d_mean_plant
(mean distance to the other plant sequences; identical sequences not counted), as neighbour_distances.py part 2 and
davg_self_excluded.py part B. Sets: sel3800 (campaign/selection_set2), pdb3825 full-length and constructs
(unchanged), and two random sets drawn as before (random_state 0) from the candidates outside sel3800: 3,800 from the
whole candidate pool and one with the species mix of sel3800.
Output: campaign/set2/family_metrics/family_metrics.tsv
"""
import sys
from pathlib import Path

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
CAMP = ROOT / "campaign"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CAMP))
sys.path.insert(0, str(CAMP / "pdb3825"))

import numpy as np
import pandas as pd

import family_metrics as fm
import plant_library_distances as pl
import select_plants as sp

SEL = CAMP / "selection_set2" / "selected_sequences.tsv"
fm.OUT = CAMP / "set2" / "family_metrics"


def queries(af):
    seq_of = dict(zip(af.seq_id, af.sequence))
    rows = []
    plants = af[af.tax_group7.eq("Viridiplantae") & ~af.in_pdb.fillna(False).astype(bool)].drop_duplicates("seq_id")
    sel = pd.read_csv(SEL, sep="\t", dtype=str).drop_duplicates("seq_id")
    pool = plants[~plants.seq_id.isin(set(sel.seq_id))]
    for r in pool.sample(3800, random_state=0).itertuples():
        rows.append(("random_pool", r.seq_id, r.db_accession, r.sequence, "af", r.seq_id))
    for org, n in sel.organism_scientific.value_counts().items():
        cand = pool[pool.organism_scientific.eq(org)]
        for r in cand.sample(min(n, len(cand)), random_state=0).itertuples():
            rows.append(("random_matched", r.seq_id, r.db_accession, r.sequence, "af", r.seq_id))
    for r in sel.itertuples():
        rows.append(("sel3800", r.seq_id, r.representative_accession, seq_of[r.seq_id], "af", r.seq_id))
    t = pd.read_csv(fm.P / "pdb3825_table.tsv", sep="\t", dtype=str)
    acc_sid = dict(zip(af.db_accession, af.seq_id))
    for r in t[t.sequence_source.ne("construct")].drop_duplicates("query_id").itertuples():
        sid = acc_sid.get(r.accession)
        rows.append(("pdb3825_full", r.query_id, r.accession, r.full_seq, "af" if sid else "", sid or ""))
    for r in t.itertuples():
        rows.append(("pdb3825_construct", f"pdb_{r.embed_id}", r.accession if isinstance(r.accession, str) else "",
                     r.construct_seq, "pdb", r.embed_id))
    q = pd.DataFrame(rows, columns=["set", "query_id", "accession", "sequence", "emb_kind", "emb_key"])
    q["qkey"] = q.set + ":" + q.query_id
    return q


def embed_metrics(q, plants):
    lib, lib_index = pl.load_subset(sp.AF_DIRS, set(plants.seq_id))
    lib_md5 = np.array([None] * len(lib), dtype=object)
    for sid, h in zip(plants.seq_id, plants.md5):
        if sid in lib_index:
            lib_md5[lib_index[sid]] = h
    lib_norm = np.einsum("ij,ij->i", lib, lib).astype(np.float32)
    af_emb, af_index = pl.load_subset(sp.AF_DIRS, set(q.loc[q.emb_kind.eq("af"), "emb_key"]))
    pdb_emb, pdb_index = pl.load_subset(sp.PDB_DIRS, set(q.loc[q.emb_kind.eq("pdb"), "emb_key"]))
    rows = {}
    todo = [(k, kind, key, fm.md5(s)) for k, kind, key, s in zip(q.qkey, q.emb_kind, q.emb_key, q.sequence)]
    for start in range(0, len(todo), 512):
        block = []
        for k, kind, key, h in todo[start:start + 512]:
            if kind == "af" and key in af_index:
                block.append((k, af_emb[af_index[key]], h))
            elif kind == "pdb" and key in pdb_index:
                block.append((k, pdb_emb[pdb_index[key]], h))
        if not block:
            continue
        x = np.stack([b[1] for b in block]).astype(np.float32)
        d2 = x @ lib.T
        d2 *= -2
        d2 += np.einsum("ij,ij->i", x, x)[:, None]
        d2 += lib_norm
        np.maximum(d2, 0, out=d2)
        d = np.sqrt(d2)
        for i, (k, _, h) in enumerate(block):
            di = d[i]
            other = di[lib_md5 != h]
            row = {"d_homolog_mean": float(di.mean()), "d_mean_plant": float(other.mean()),
                   "d_nearest_plant": float(other.min())}
            for r in fm.RADII:
                row[f"n_within_{r}"] = int((other < r).sum())
            rows[k] = row
        print(f"embed {min(start + 512, len(todo)):,}/{len(todo):,}", flush=True)
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    fm.OUT.mkdir(parents=True, exist_ok=True)
    af = pd.read_parquet(ROOT / "af_queries.parquet",
                         columns=["db_accession", "seq_id", "sequence", "tax_group7", "organism_scientific",
                                  "in_pdb", "plddt_global"])
    af["seq_id"] = af.seq_id.astype(str)
    af["db_accession"] = af.db_accession.astype(str)
    plants = af[af.tax_group7.eq("Viridiplantae")].drop_duplicates("seq_id").copy()
    plants["md5"] = plants.sequence.map(fm.md5)
    print(f"plant target sequences {len(plants):,}", flush=True)
    q = queries(af)
    print(q.groupby("set").size().to_string(), flush=True)
    q.drop(columns=["sequence"]).to_csv(fm.OUT / "queries.tsv", sep="\t", index=False)
    mm = fm.run_mmseqs(q, plants)
    em = embed_metrics(q, plants)
    res = q.drop(columns=["sequence"]).set_index("qkey").join(mm).join(em)
    res["length"] = q.set_index("qkey").sequence.str.len()
    plddt = af.drop_duplicates("db_accession").set_index("db_accession").plddt_global.astype(float)
    if plddt.max() <= 1.5:
        plddt = plddt * 100
    res["plddt"] = res.accession.map(plddt)
    res["organism"] = res.accession.map(af.drop_duplicates("db_accession").set_index("db_accession").organism_scientific)
    res.reset_index().to_csv(fm.OUT / "family_metrics.tsv", sep="\t", index=False)
    print(res.groupby("set")[["n_plant_homologs", "d_homolog_mean", "d_nearest_plant", "d_mean_plant"]]
          .median().to_string(), flush=True)
    (fm.OUT / "DONE").write_text("done\n")
    print("FAMILY_METRICS_SET2_DONE", flush=True)


if __name__ == "__main__":
    main()
