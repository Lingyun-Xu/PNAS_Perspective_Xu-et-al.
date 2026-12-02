#!/usr/bin/env python3
"""Distance from every candidate of the pool (the 179,596 unique plant sequences without a PDB structure, in the pool
order of select_plants.py) to the closest of the 3,800 sel3800 proteins, for main-text Fig. 3c (pool minus sel3800
against the September 2026 PDB plus sel3800). Raw Euclidean minima between ESM-2 mean embeddings, as in the selection;
for a sel3800 protein, its own row is excluded (distance to the closest other sel3800 protein).
Check: for the 175,537 candidates of the counterfactual evaluation, min(full_2026, d_to_sel3800) must equal
full_plus_sel3800 of evaluation_distances.parquet.
Output: campaign/maintext_fig3/pool_to_sel3800.npz (d_to_sel3800, is_sel3800, seq_id, representative_accession)"""
import sys

sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6/campaign")

import numpy as np
import pandas as pd

import plant_library_distances as pl
import select_plants as sp

OUT = sp.ROOT / "campaign" / "maintext_fig3"
OUT.mkdir(parents=True, exist_ok=True)
rep, accs = sp.load_pool()
plant_emb, plant_index = pl.load_subset(sp.AF_DIRS, set(rep.seq_id))
meta = sp.align_meta(rep, accs, plant_index)
seq_ids = meta["seq_id"]
n = len(seq_ids)
slot = {s: i for i, s in enumerate(seq_ids)}
sel = set()
for path in sorted(sp.OUT.glob("round_*/selected_seq_ids.txt")):
    sel.update(slot[s] for s in path.read_text().split())
sel = np.array(sorted(sel), dtype=np.int64)
assert len(sel) == 3800, len(sel)
is_sel = np.zeros(n, dtype=bool)
is_sel[sel] = True
lib = plant_emb[sel]
ln = np.einsum("ij,ij->i", lib, lib).astype(np.float32)
d = np.empty(n, dtype=np.float32)
for s in range(0, n, 4096):
    e = min(n, s + 4096)
    q = plant_emb[s:e]
    d2 = q @ lib.T
    d2 *= np.float32(-2)
    d2 += np.einsum("ij,ij->i", q, q).astype(np.float32)[:, None]
    d2 += ln
    np.maximum(d2, 0, out=d2)
    rows = np.arange(s, e)
    member = is_sel[rows]
    if member.any():
        d2[np.flatnonzero(member), np.searchsorted(sel, rows[member])] = np.inf
    d[s:e] = np.sqrt(d2.min(axis=1))
np.savez(OUT / "pool_to_sel3800.npz", d_to_sel3800=d, is_sel3800=is_sel, seq_id=np.array(seq_ids),
         representative_accession=np.array(meta["rep_acc"]))
print("pool", n, "sel3800", int(is_sel.sum()), "median distance to sel3800 (others)", float(np.median(d[~is_sel])),
      flush=True)

ev = pd.read_parquet(sp.ROOT / "campaign/counterfactual/evaluation_distances.parquet",
                     columns=["seq_id", "full_2026", "full_plus_sel3800"])
pos = ev.seq_id.astype(str).map(slot).to_numpy()
got = np.minimum(ev.full_2026.to_numpy(np.float32), d[pos])
print("check vs evaluation_distances: rows", len(ev), "max |diff|",
      float(np.abs(got - ev.full_plus_sel3800.to_numpy(np.float32)).max()), flush=True)
print("DONE", flush=True)
