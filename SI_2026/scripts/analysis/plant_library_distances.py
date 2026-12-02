#!/usr/bin/env python3
"""Homologous distance and nearest-PDB distance for AFDB v6 Viridiplantae.

d_nearest_now is the finished all-PDB distance. d_nearest_excl is the same
search after removing plant PDB sequences whose first plant-chain release is
after 2021-02-03. Self chains are still removed. The homologous distance is
the mean Euclidean distance to every Viridiplantae embedding, including the
zero self term, matching the earlier plant-selection script.
"""
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

import compute_distances as cd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
WALL = date(2021, 2, 3)
AF_DIRS = [
    "af_emb", "af_emb_p1", "af_emb_p2", "af_emb_p3",
    "af_long_p0", "af_long_p1", "af_long_p2", "af_long_p3",
]
PDB_DIRS = [
    "pdb_short_p0", "pdb_short_p1", "pdb_short_p2",
    "pdb_rec_s0", "pdb_rec_s1", "pdb_rec_s2", "pdb_rec_s3",
    "pdb_long_v6", "pdb_rec_long", "pdb_rec_long0", "pdb_rec_long1",
]


def parse_day(value):
    text = str(value)[:10]
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def load_subset(directories, keep):
    import torch
    index = {}
    ids = []
    for directory in directories:
        for path in sorted(Path(directory).glob("shard_*.pt")):
            obj = torch.load(path, map_location="cpu", weights_only=False)
            for name in obj["ids"]:
                if name in keep and name not in index:
                    index[name] = len(ids)
                    ids.append(name)
            del obj
    emb = np.empty((len(ids), 1280), dtype=np.float32)
    for directory in directories:
        for path in sorted(Path(directory).glob("shard_*.pt")):
            obj = torch.load(path, map_location="cpu", weights_only=False)
            arr = obj["emb"].float().numpy()
            for i, name in enumerate(obj["ids"]):
                slot = index.get(name)
                if slot is not None:
                    emb[slot] = arr[i]
            del obj, arr
    return emb, index


def excluded_ids():
    kinds = pd.read_csv(ROOT / "plant_org_kind.tsv", sep="\t", dtype=str).fillna("")
    plant_org = set(kinds.loc[kinds.kind.isin(["land", "algae"]), "org"])
    chains = pd.read_parquet(
        ROOT / "pdb_fasta/pdb_chain_map.parquet",
        columns=["embed_id", "source_organism", "initial_release_date"],
    )
    org = chains.source_organism.fillna("").astype(str).str.strip()
    plants = chains.loc[org.isin(plant_org)].copy()
    plants["day"] = plants.initial_release_date.map(parse_day)
    plants = plants[plants.day.notna() & (plants.day <= date(2026, 9, 30))]
    first = plants.groupby("embed_id").day.min()
    chosen = first[first > WALL]
    print(f"exclude_ids {len(chosen):,}  first_min {chosen.min() if len(chosen) else None} first_max {chosen.max() if len(chosen) else None}", flush=True)
    if not 3000 <= len(chosen) <= 4500:
        raise SystemExit(f"expected about 3825 excluded sequences, found {len(chosen)}")
    return set(chosen.index.astype(str))


def prepare_pdb(exclude):
    pdb_emb, pdb_index = cd.load_emb([str(ROOT / name) for name in PDB_DIRS])
    chains = pd.read_parquet(ROOT / "pdb_fasta/pdb_chain_map.parquet")
    id_col = "embed_id"
    chains = chains[chains[id_col].isin(pdb_index)].copy()
    chains["row"] = chains[id_col].map(pdb_index)
    row_chains = [[] for _ in range(len(pdb_emb))]
    row_seq = [None] * len(pdb_emb)
    row_eid = [None] * len(pdb_emb)
    for row, pdb, auth, seq, eid in zip(
            chains.row.tolist(), chains.pdb_id.tolist(), chains.auth_asym_id.tolist(),
            chains.sequence_clean.tolist(), chains[id_col].tolist()):
        row_chains[int(row)].append((str(pdb).upper(), str(auth)))
        row_seq[int(row)] = seq
        row_eid[int(row)] = str(eid)
    present = [i for i, items in enumerate(row_chains) if items]
    pdb_emb = pdb_emb[present]
    row_chains = [row_chains[i] for i in present]
    row_seq = [row_seq[i] for i in present]
    row_eid = [row_eid[i] for i in present]
    drop = np.array([eid in exclude for eid in row_eid], dtype=bool)
    print(f"PDB rows {len(pdb_emb):,}  excluded_rows {int(drop.sum()):,}", flush=True)

    sifts = pd.read_csv(ROOT / "sifts_self_chains.tsv", sep="\t", dtype=str)
    sifts["PDB"] = sifts.PDB.str.upper()
    self_chains = {}
    for acc, pdb, chain in zip(sifts.SP_PRIMARY, sifts.PDB, sifts.CHAIN):
        self_chains.setdefault(acc, set()).add((pdb, str(chain)))
    seq_to_rows = {}
    for i, seq in enumerate(row_seq):
        if seq:
            seq_to_rows.setdefault(seq, []).append(i)
    unique_seqs = list(seq_to_rows.keys())
    kmers = cd.kmer_index(unique_seqs)
    chain_rows = {}
    for i, items in enumerate(row_chains):
        for pdb, auth in items:
            chain_rows.setdefault((pdb, auth), []).append(i)

    def near_rows(seq):
        rows = set(seq_to_rows.get(seq, ()))
        if len(seq) < 15:
            return rows
        keys = [seq[len(seq) // 5:len(seq) // 5 + 10], seq[len(seq) // 2:len(seq) // 2 + 10]]
        hits = []
        for key in keys:
            hits.extend(kmers.get(key, [])[:40])
        seen = set()
        for j in hits:
            if j in seen:
                continue
            seen.add(j)
            other = unique_seqs[j]
            if other != seq and cd.identity_hit(seq, other):
                rows.update(seq_to_rows[other])
        return rows

    def sifts_forbidden(acc):
        owned = self_chains.get(acc)
        if not owned:
            return set()
        hit = set()
        for key in owned:
            hit.update(chain_rows.get(key, ()))
        bad = set()
        for i in hit:
            if all((p, a) in owned for p, a in row_chains[i]):
                bad.add(i)
        return bad

    return pdb_emb, drop, near_rows, sifts_forbidden


def mean_homolog(emb):
    n = len(emb)
    norms = (emb * emb).sum(axis=1).astype(np.float32)
    out = np.empty(n, dtype=np.float32)
    chunk = 512
    for start in range(0, n, chunk):
        sl = slice(start, min(n, start + chunk))
        q = emb[sl]
        d2 = q @ emb.T
        d2 *= -2
        d2 += (q * q).sum(axis=1, keepdims=True)
        d2 += norms
        np.maximum(d2, 0, out=d2)
        dist = np.sqrt(d2, dtype=np.float32)
        out[sl] = dist.sum(axis=1) / n
        print(f"homolog {min(n, start + chunk):,}/{n:,}", flush=True)
    return out


def nearest_excluding(queries, plant_emb, plant_index, pdb_emb, drop, near_rows, sifts_forbidden):
    n = len(queries)
    rows = []
    missing = 0
    for sid in queries.seq_id.astype(str):
        slot = plant_index.get(sid)
        if slot is None:
            missing += 1
            rows.append(-1)
        else:
            rows.append(slot)
    if missing:
        raise SystemExit(f"{missing} plant sequences have no embedding")
    Q = plant_emb[np.asarray(rows, dtype=np.int64)]
    pdb_norm = (pdb_emb * pdb_emb).sum(axis=1).astype(np.float32)
    d_excl = np.full(n, np.nan, dtype=np.float32)
    ident_cache = {}
    chunk = 256
    stored = queries.d_nearest_now.to_numpy(np.float32)
    for start in range(0, n, chunk):
        sl = slice(start, min(n, start + chunk))
        q = Q[sl]
        d2 = q @ pdb_emb.T
        d2 *= -2
        d2 += (q * q).sum(axis=1, keepdims=True)
        d2 += pdb_norm
        np.maximum(d2, 0, out=d2)
        dist = np.sqrt(d2, dtype=np.float32)
        accs = queries.db_accession.iloc[sl].tolist()
        seqs = queries.sequence.iloc[sl].tolist()
        if start == 0:
            check = []
            expect = []
        for j, (acc, seq) in enumerate(zip(accs, seqs)):
            if seq not in ident_cache:
                ident_cache[seq] = near_rows(seq)
            forbid = set(ident_cache[seq])
            forbid |= sifts_forbidden(acc)
            row = dist[j].copy()
            if forbid:
                row[list(forbid)] = np.inf
            if start == 0:
                finite = np.isfinite(row) & (row < np.inf)
                win = cd.masked_argmin(row, finite)
                check.append(np.nan if win is None else row[win])
                expect.append(stored[j])
            row[drop] = np.inf
            finite = np.isfinite(row) & (row < np.inf)
            win = cd.masked_argmin(row, finite)
            if win is not None:
                d_excl[start + j] = row[win]
        if start == 0:
            got = np.asarray(check, dtype=np.float64)
            exp = np.asarray(expect, dtype=np.float64)
            both = np.isfinite(got) & np.isfinite(exp)
            gap = np.max(np.abs(got[both] - exp[both])) if both.any() else 0.0
            print(f"nearest_check n {int(both.sum())} max_abs_diff {gap:.6f}", flush=True)
            if gap > 1e-2:
                raise SystemExit("recomputed all-PDB nearest does not match d_nearest_now")
        done = min(n, start + chunk)
        print(f"nearest_excl {done:,}/{n:,}", flush=True)
    return d_excl


def main():
    outdir = ROOT / "distances/plant_library"
    outdir.mkdir(parents=True, exist_ok=True)
    exclude = excluded_ids()
    (outdir / "excluded_embed_ids.txt").write_text("\n".join(sorted(exclude)) + "\n")

    plants = pd.read_parquet(
        ROOT / "af_queries.parquet",
        columns=["db_accession", "seq_id", "sequence", "tax_group7", "organism_scientific", "in_pdb", "plddt_global"],
    )
    plants = plants[plants.tax_group7.eq("Viridiplantae")].reset_index(drop=True)
    dist = pd.read_parquet(
        ROOT / "distances/template_distances.parquet",
        columns=["db_accession", "d_nearest_now", "nearest_now_embed_id"],
    )
    plants = plants.merge(dist, on="db_accession", how="inner")
    print(f"plant_rows {len(plants):,}  sequences {plants.seq_id.nunique():,}", flush=True)

    keep = set(plants.seq_id.astype(str))
    plant_emb, plant_index = load_subset([str(ROOT / name) for name in AF_DIRS], keep)
    print(f"plant embeddings {plant_emb.shape}", flush=True)
    homolog = mean_homolog(plant_emb)
    homolog_of = {name: float(homolog[slot]) for name, slot in plant_index.items()}
    plants["d_homolog"] = plants.seq_id.astype(str).map(homolog_of).astype(np.float32)

    pdb_emb, drop, near_rows, sifts_forbidden = prepare_pdb(exclude)
    plants["d_nearest_excl"] = nearest_excluding(
        plants, plant_emb, plant_index, pdb_emb, drop, near_rows, sifts_forbidden)
    changed = plants.d_nearest_excl > (plants.d_nearest_now.astype(float) + 1e-3)
    print(f"nearest_changed {int(changed.fillna(False).sum()):,} of {len(plants):,}", flush=True)
    print(f"median_homolog {plants.d_homolog.median():.4f}", flush=True)
    print(f"median_nearest_all {plants.d_nearest_now.median():.4f}", flush=True)
    print(f"median_nearest_excl {plants.d_nearest_excl.median():.4f}", flush=True)
    keep_cols = [
        "db_accession", "seq_id", "organism_scientific", "in_pdb", "plddt_global",
        "d_homolog", "d_nearest_now", "d_nearest_excl", "nearest_now_embed_id",
    ]
    dest = outdir / "plant_library_distances.parquet"
    plants[keep_cols].to_parquet(dest, index=False)
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
