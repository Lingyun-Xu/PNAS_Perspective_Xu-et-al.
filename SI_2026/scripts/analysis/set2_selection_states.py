#!/usr/bin/env python3
"""sel3800 of the revised SI: the 3,800 candidates selected against the baseline template pool.

The selection was first run on 28 Oct 2026 (counterfactual/cf_sel3800_selected.tsv). This script is self-contained:
it computes the round-0 pool sums and template minima, checks them against the saved round-0 arrays of that run
(counterfactual/pool_sums_round0.npy, mins_round0.npz) when present, repeats the 38 rounds and checks that every round
picks the same 100 proteins as the saved selection; it also saves the states of the rounds.

Candidate pool: the 179,596 unique sequences of the 182,501 AFDB v6 Viridiplantae accessions without a SIFTS-mapped PDB
chain. Baseline template pool: the 186,823 unique PDB protein sequences released up to 30 September 2026 without the
3,825 plant sequences first released after 3 February 2021 (pdb3825), 182,998 sequences.
Each round: d_min = distance to the nearest sequence of the template pool (baseline + proteins selected so far);
d_avg = mean distance to the other candidates still in the candidate pool; score = (d_min / d_avg) / pLDDT
(select_plants.score_rows; its L2 normalisation and the selection code's mean, which counts the candidate's own zero
distance, rescale all scores of a round by one factor and change no ranking); the 100 highest scores move from the
candidate pool to the template pool. 38 rounds.

Outputs (campaign/set2/):
  selected_accessions.tsv  the 3,800 selected sequences, one row per accession: round, rank_in_round, seq_id,
                           db_accession, af_id, representative_accession, organism_scientific, length, plddt, score,
                           min_dist (d_min) and avg_dist (d_avg without the own zero distance) when selected
  candidates.tsv.gz        slot -> seq_id, representative_accession, organism_scientific, plddt (pool order)
  rounds.npz               round 0 and round 37: slots of the candidates still in the pool, d_min, d_avg, picked
  evaluation.parquet       the 175,796 candidates never selected: d_min to the baseline template pool (base),
                           to the baseline plus pdb3825 = the September 2026 PDB (real), to the baseline plus the
                           3,800 (ai); d_avg in the full candidate pool of 179,596 (d_avg_full) and in the candidate
                           pool after the 3,800 left it, 175,796 (d_avg_after)
  check.json               reproduction check against cf_sel3800_selected.tsv
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
CAMP = ROOT / "campaign"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CAMP))

import numpy as np
import pandas as pd

import compute_distances as cd
import plant_library_distances as pl
import select_plants as sp

CF = CAMP / "counterfactual"
OUT = CAMP / "set2"
PDB3825 = ROOT / "distances" / "plant_library" / "excluded_embed_ids.txt"
ROUNDS, PER_ROUND = 38, 100
SAVE_ROUNDS = (0, 37)
CHUNK = 2048


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def distances(q, lib, q_norm, lib_norm):
    """Euclidean distances from the squared norms and the dot products (float32), as in the selection code"""
    d2 = q @ lib.T
    d2 *= np.float32(-2)
    d2 += q_norm[:, None]
    d2 += lib_norm
    np.maximum(d2, 0, out=d2)
    return np.sqrt(d2, out=d2)


def sq_norm(x):
    return np.einsum("ij,ij->i", x, x).astype(np.float32)


def min_to(query, lib):
    out = np.full(len(query), np.inf, dtype=np.float32)
    qn, ln = sq_norm(query), sq_norm(lib)
    for s in range(0, len(query), CHUNK):
        e = min(len(query), s + CHUNK)
        out[s:e] = distances(query[s:e], lib, qn[s:e], ln).min(axis=1)
    return out


def pool_sums(emb):
    n, norm = len(emb), sq_norm(emb)
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        out[s:e] = distances(emb[s:e], emb, norm[s:e], norm).sum(axis=1, dtype=np.float64)
    return out


def genus_group(org):
    g = str(org).split()[0] if str(org).split() else ""
    return g if g in ("Oryza", "Zea", "Glycine", "Arabidopsis") else "other"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep, accs = sp.load_pool()
    emb, index = pl.load_subset(sp.AF_DIRS, set(rep.seq_id))
    meta = sp.align_meta(rep, accs, index)
    n = len(emb)
    if n != 179596:
        raise SystemExit(f"expected 179,596 candidates, found {n}")
    norm = sq_norm(emb)
    plddt = meta["plddt"]
    s0 = pool_sums(emb)
    log("round-0 pool sums computed")
    pdb_emb, pdb_index = cd.load_emb(sp.PDB_DIRS)
    recent = set(PDB3825.read_text().split())
    in_recent = np.zeros(len(pdb_emb), dtype=bool)
    in_recent[[pdb_index[e] for e in recent]] = True
    if len(pdb_emb) != 186823 or int(in_recent.sum()) != 3825:
        raise SystemExit(f"template pool sizes: {len(pdb_emb)} sequences, {int(in_recent.sum())} pdb3825")
    d_l0 = min_to(emb, pdb_emb[~in_recent])                       # baseline template pool (182,998 sequences)
    d_full = np.minimum(d_l0, min_to(emb, pdb_emb[in_recent]))    # September 2026 PDB template pool (186,823)
    del pdb_emb
    log("round-0 minima to the baseline and to the September 2026 PDB template pools computed")
    rel = d_l0_diff = d_full_diff = None
    if (CF / "pool_sums_round0.npy").exists():
        saved_s0 = np.load(CF / "pool_sums_round0.npy")
        z = np.load(CF / "mins_round0.npz")
        rel = float(np.max(np.abs(saved_s0 - s0) / saved_s0))
        d_l0_diff = float(np.max(np.abs(z["d_l0"] - d_l0)))
        saved_full = np.min(np.stack([z[k] for k in z.files]), axis=0)
        d_full_diff = float(np.max(np.abs(saved_full - d_full)))
        log(f"against the saved round-0 arrays: pool sums max rel diff {rel:.2e}, baseline minima {d_l0_diff:.2e}, "
            f"September 2026 minima {d_full_diff:.2e}")

    alive = np.ones(n, dtype=bool)
    sums = s0.copy()
    mins = d_l0.copy()
    n_alive = n
    picks, states = [], {}
    for rnd in range(ROUNDS):
        slots = np.flatnonzero(alive)
        avg = (sums[slots] / n_alive).astype(np.float32)          # the selection code's mean (own zero included)
        score = sp.score_rows(mins[slots], avg, plddt[slots])
        picked = np.argsort(-score)[:PER_ROUND]
        chosen = slots[picked]
        if rnd in SAVE_ROUNDS:
            states[rnd] = {"slots": slots.astype(np.int32), "d_min": mins[slots].copy(),
                           "d_avg": (sums[slots] / (n_alive - 1)).astype(np.float32),
                           "picked": np.isin(slots, chosen)}
        for rank, j in enumerate(picked, start=1):
            s = int(slots[j])
            picks.append((rnd, rank, s, float(score[j]), float(mins[s]), float(sums[s] / (n_alive - 1))))
        alive[chosen] = False
        n_alive -= len(chosen)
        rest = np.flatnonzero(alive)
        p, pn = emb[chosen], norm[chosen]
        for start in range(0, len(rest), 8192):
            idx = rest[start:start + 8192]
            d = distances(emb[idx], p, norm[idx], pn)
            sums[idx] -= d.sum(axis=1, dtype=np.float64)
            mins[idx] = np.minimum(mins[idx], d.min(axis=1))
        log(f"round {rnd}: picked {len(chosen)}, pool {n_alive:,}, median d_min of picks {np.median(mins[chosen]):.3f}")

    sel = pd.DataFrame(picks, columns=["round", "rank_in_round", "slot", "score", "min_dist", "avg_dist"])
    sel["seq_id"] = [meta["seq_id"][s] for s in sel.slot]
    saved = pd.read_csv(CF / "cf_sel3800_selected.tsv", sep="\t", dtype={"seq_id": str})
    same = sum(set(sel.loc[sel["round"] == r, "seq_id"]) == set(saved.loc[saved["round"] == r, "seq_id"])
               for r in range(ROUNDS))
    order = bool((sel.seq_id.to_numpy() == saved.seq_id.astype(str).to_numpy()).all())
    check = {"rounds_identical": int(same), "rounds": ROUNDS, "same_order_within_rounds": order,
             "saved_pool_sums_max_rel_diff": rel, "saved_baseline_minima_max_abs_diff": d_l0_diff,
             "saved_sept2026_minima_max_abs_diff": d_full_diff, "n_selected": int(sel.seq_id.nunique())}
    (OUT / "check.json").write_text(json.dumps(check, indent=1))
    log(f"check {check}")
    if same != ROUNDS:
        raise SystemExit("the repeated selection differs from cf_sel3800_selected.tsv")

    out = []
    for r in sel.itertuples(index=False):
        s = r.slot
        for acc in meta["all_acc"][s]:
            out.append({"round": r.round, "rank_in_round": r.rank_in_round, "seq_id": meta["seq_id"][s],
                        "db_accession": acc, "af_id": f"AF-{acc}-F1", "representative_accession": meta["rep_acc"][s],
                        "organism_scientific": meta["organism"][s], "length": int(meta["length"][s]),
                        "plddt": float(plddt[s]), "score": r.score, "min_dist": r.min_dist, "avg_dist": r.avg_dist})
    pd.DataFrame(out).to_csv(OUT / "selected_accessions.tsv", sep="\t", index=False)
    pd.DataFrame({"slot": np.arange(n), "seq_id": meta["seq_id"], "representative_accession": meta["rep_acc"],
                  "organism_scientific": meta["organism"], "plddt": plddt}).to_csv(
        OUT / "candidates.tsv.gz", sep="\t", index=False)
    np.savez_compressed(OUT / "rounds.npz", **{f"{k}_r{r}": v for r, st in states.items() for k, v in st.items()})

    ev = np.flatnonzero(alive)
    table = pd.DataFrame({
        "pool_position": ev.astype(np.int32),
        "seq_id": [meta["seq_id"][s] for s in ev],
        "representative_accession": [meta["rep_acc"][s] for s in ev],
        "organism_scientific": [meta["organism"][s] for s in ev],
        "plddt": plddt[ev],
        "base": d_l0[ev], "real": d_full[ev], "ai": mins[ev],
        "d_avg_full": (s0[ev] / (n - 1)).astype(np.float32),
        "d_avg_after": (sums[ev] / (n_alive - 1)).astype(np.float32),
    })
    table["genus_group"] = table.organism_scientific.map(genus_group)
    table.to_parquet(OUT / "evaluation.parquet", index=False)
    log(f"evaluation set {len(table):,}; median d_avg full {table.d_avg_full.median():.4f}, "
        f"after {table.d_avg_after.median():.4f}")
    (OUT / "SET2_STATES_DONE").write_text("done\n")
    log("SET2_STATES_DONE")


if __name__ == "__main__":
    main()
