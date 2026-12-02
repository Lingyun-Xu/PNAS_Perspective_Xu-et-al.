#!/usr/bin/env python3
"""Select 3,800 AFDB v6 Viridiplantae proteins with no experimental structure.

Thirty-eight rounds add 100 sequences to the PDB embedding library. The score
matches analysis_avg_vs_min_L2_scaled_plddt.py:

    score = (L2-normalized min distance to the PDB library * 100)
            / (L2-normalized mean distance inside the remaining pool * pLDDT)

The mean includes the zero self-distance. The minimum is the raw Euclidean
minimum, with no SIFTS self-removal. Each round writes a scatter and a
free-energy difference against round 0.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6")

import numpy as np
import pandas as pd
import torch

import compute_distances as cd
import plant_library_distances as pl

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
OUT = ROOT / "campaign" / "selection_3800"
AF_DIRS = [str(ROOT / name) for name in [
    "af_emb", "af_emb_p1", "af_emb_p2", "af_emb_p3",
    "af_long_p0", "af_long_p1", "af_long_p2", "af_long_p3",
]]
PDB_DIRS = [str(ROOT / name) for name in [
    "pdb_short_p0", "pdb_short_p1", "pdb_short_p2",
    "pdb_rec_s0", "pdb_rec_s1", "pdb_rec_s2", "pdb_rec_s3",
    "pdb_long_v6", "pdb_rec_long", "pdb_rec_long0", "pdb_rec_long1",
]]
ROUNDS = 38
PER_ROUND = 100
TARGET = ROUNDS * PER_ROUND
CHUNK = 2048
GREEN = "#0eb519"


def threads():
    n = int(os.environ.get("NSLOTS", "1"))
    torch.set_num_threads(n)
    return n


def load_pool():
    cols = [
        "db_accession", "seq_id", "tax_group7", "organism_scientific",
        "in_pdb", "plddt_global", "length",
    ]
    df = pd.read_parquet(ROOT / "af_queries.parquet", columns=cols)
    plants = df[df.tax_group7.eq("Viridiplantae")].copy()
    pool = plants[~plants.in_pdb.fillna(False).astype(bool)].copy()
    pool["seq_id"] = pool.seq_id.astype(str)
    pool["db_accession"] = pool.db_accession.astype(str)
    print(
        f"plant_rows {len(plants):,}  pool_rows {len(pool):,}  "
        f"pool_sequences {pool.seq_id.nunique():,}",
        flush=True,
    )
    if not 180000 <= len(pool) <= 184000:
        raise SystemExit(f"pool row count {len(pool)} is not the 182,501 no-structure set")
    plddt = pool.plddt_global.astype(float)
    scale = "0-100"
    if float(plddt.max()) <= 1.5:
        pool["plddt_global"] = plddt * 100.0
        scale = "scaled from 0-1 to 0-100"
    print(f"plddt {scale} min {pool.plddt_global.min():.3f} max {pool.plddt_global.max():.3f}", flush=True)
    rep_idx = pool.groupby("seq_id").plddt_global.idxmin()
    rep = pool.loc[rep_idx, ["seq_id", "db_accession", "organism_scientific", "plddt_global", "length"]].copy()
    accs = pool.groupby("seq_id").db_accession.apply(lambda s: tuple(sorted(set(s)))).to_dict()
    return rep.reset_index(drop=True), accs


def align_meta(rep, accs, index):
    missing = [sid for sid in rep.seq_id if sid not in index]
    if missing:
        raise SystemExit(f"{len(missing)} pool sequences have no embedding, first {missing[:5]}")
    n = len(index)
    seq_ids = [None] * n
    for sid, slot in index.items():
        seq_ids[slot] = sid
    by_id = rep.set_index("seq_id")
    plddt = np.empty(n, dtype=np.float32)
    length = np.empty(n, dtype=np.int32)
    organism = []
    rep_acc = []
    all_acc = []
    for sid in seq_ids:
        row = by_id.loc[sid]
        plddt[index[sid]] = float(row.plddt_global)
        length[index[sid]] = int(row.length)
        organism.append(str(row.organism_scientific))
        rep_acc.append(str(row.db_accession))
        all_acc.append(accs[sid])
    if any(s is None for s in seq_ids):
        raise SystemExit("embedding index has a hole")
    return {
        "seq_id": seq_ids,
        "plddt": plddt,
        "length": length,
        "organism": organism,
        "rep_acc": rep_acc,
        "all_acc": all_acc,
    }


def pairwise_min(query, library, chunk=CHUNK):
    n = len(query)
    out = np.empty(n, dtype=np.float32)
    lib_norm = np.einsum("ij,ij->i", library, library).astype(np.float32)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        q = query[start:stop]
        d2 = q @ library.T
        d2 *= np.float32(-2)
        d2 += np.einsum("ij,ij->i", q, q).astype(np.float32)[:, None]
        d2 += lib_norm
        np.maximum(d2, 0, out=d2)
        out[start:stop] = np.sqrt(d2).min(axis=1)
        print(f"min {stop:,}/{n:,}", flush=True)
    return out


def pairwise_mean(query, library, chunk=CHUNK):
    n = len(query)
    width = len(library)
    out = np.empty(n, dtype=np.float32)
    lib_norm = np.einsum("ij,ij->i", library, library).astype(np.float32)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        q = query[start:stop]
        d2 = q @ library.T
        d2 *= np.float32(-2)
        d2 += np.einsum("ij,ij->i", q, q).astype(np.float32)[:, None]
        d2 += lib_norm
        np.maximum(d2, 0, out=d2)
        out[start:stop] = np.sqrt(d2).sum(axis=1) / np.float32(width)
        print(f"mean {stop:,}/{n:,}", flush=True)
    return out


def l2_normalize(values):
    norm = np.linalg.norm(values.astype(np.float64))
    if norm == 0:
        return np.zeros_like(values)
    return (values / np.float32(norm)).astype(np.float32)


def score_rows(min_d, avg_d, plddt):
    min_norm = l2_normalize(min_d)
    avg_norm = l2_normalize(avg_d)
    score = np.full(len(min_d), -np.inf, dtype=np.float64)
    ok = (
        np.isfinite(min_d) & np.isfinite(avg_d) & np.isfinite(plddt)
        & (plddt > 0) & (avg_norm > 0) & np.isfinite(min_norm)
    )
    score[ok] = (min_norm[ok].astype(np.float64) * 100.0) / (
        avg_norm[ok].astype(np.float64) * plddt[ok].astype(np.float64)
    )
    return score


def frozen_limits(min_d, avg_d):
    path = OUT / "limits.json"
    if path.exists():
        saved = json.loads(path.read_text())
        return tuple(saved["xlim"]), tuple(saved["ylim"])
    xmax = float(np.nanpercentile(min_d, 99.9))
    ymin = float(np.nanpercentile(avg_d, 0.1))
    ymax = float(np.nanpercentile(avg_d, 99.9))
    if xmax <= 6.2 and 1.5 <= ymin and ymax <= 7.2:
        xlim, ylim = (0.0, 6.0), (2.0, 7.0)
    else:
        xlim = (0.0, xmax * 1.05)
        ylim = (max(0.0, ymin * 0.9), ymax * 1.05)
    path.write_text(json.dumps({"xlim": xlim, "ylim": ylim}))
    print(f"limits xlim {xlim} ylim {ylim}", flush=True)
    return xlim, ylim


def free_energy_difference(x1, y1, x2, y2, ax, xlim, ylim, vmax=6):
    hist1 = np.histogram2d(x1, y1, bins=[150, 150], range=[list(xlim), list(ylim)], density=True)
    hist2 = np.histogram2d(x2, y2, bins=[150, 150], range=[list(xlim), list(ylim)], density=True)
    xedge, yedge = hist1[1], hist1[2]
    area = (xedge[1] - xedge[0]) * (yedge[1] - yedge[0])
    free1 = -np.log(hist1[0] * area)
    free2 = -np.log(hist2[0] * area)
    free1[np.isinf(free1)] = np.nan
    free2[np.isinf(free2)] = np.nan
    if not np.isfinite(free1).any():
        free1 = np.zeros_like(free1)
    if not np.isfinite(free2).any():
        free2 = np.zeros_like(free2)
    delta1 = free1 - np.nanmin(free1)
    delta2 = free2 - np.nanmin(free2)
    nan1 = np.isnan(delta1)
    nan2 = np.isnan(delta2)
    delta1 = np.where(nan1 & ~nan2, vmax, delta1)
    delta2 = np.where(nan2 & ~nan1, vmax, delta2)
    comparison = delta1 - delta2
    xx = (xedge[:-1] + xedge[1:]) / 2
    yy = (yedge[:-1] + yedge[1:]) / 2
    levels = np.linspace(-vmax, vmax, vmax * 10 + 1)
    return ax.contourf(xx, yy, comparison.T, levels, vmin=-vmax, vmax=vmax, cmap="seismic")


def style(ax):
    import matplotlib.pyplot as plt
    for side in ("top", "bottom", "left", "right"):
        ax.spines[side].set_linewidth(1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=1.2, length=4)
    return plt


def plot_round(rnd, min_d, avg_d, chosen, xlim, ylim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = OUT / f"round_{rnd:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    base_min = np.load(OUT / "round_000" / "min_dist.npy")
    base_avg = np.load(OUT / "round_000" / "avg_dist.npy")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.scatter(min_d, avg_d, s=3, c=GREEN, alpha=0.12, linewidths=0, rasterized=True)
    if len(chosen):
        ax.scatter(min_d[chosen], avg_d[chosen], s=12, c="#111111", alpha=0.85, linewidths=0, label="Selected")
        ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Nearest PDB distance")
    ax.set_ylabel("Average homologous distance")
    ax.set_title(f"Round {rnd}  remaining {len(min_d):,}")
    style(ax)
    fig.tight_layout()
    fig.savefig(folder / "scatter.png", dpi=200, bbox_inches="tight")
    fig.savefig(folder / "scatter.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    cf = free_energy_difference(min_d, avg_d, base_min, base_avg, ax, xlim, ylim)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Nearest PDB distance")
    ax.set_ylabel("Average homologous distance")
    ax.set_title(f"Round {rnd} minus round 0")
    style(ax)
    bar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("Free-energy difference")
    fig.tight_layout()
    fig.savefig(folder / "density_difference.png", dpi=200, bbox_inches="tight")
    fig.savefig(folder / "density_difference.pdf", bbox_inches="tight")
    plt.close(fig)


def completed_rounds():
    n = 0
    while (OUT / f"round_{n:03d}" / "done").exists():
        n += 1
    return n


def chosen_slots(meta, rnd):
    folder = OUT / f"round_{rnd:03d}"
    seqs = (folder / "selected_seq_ids.txt").read_text().split()
    index = {sid: i for i, sid in enumerate(meta["seq_id"])}
    return np.array([index[sid] for sid in seqs], dtype=np.int64)


def write_tables(meta):
    rows = []
    slot_of = {sid: i for i, sid in enumerate(meta["seq_id"])}
    n = completed_rounds()
    for rnd in range(n):
        folder = OUT / f"round_{rnd:03d}"
        seqs = (folder / "selected_seq_ids.txt").read_text().split()
        scores = pd.read_csv(folder / "selected_scores.tsv", sep="\t")
        by_seq = scores.set_index("seq_id")
        for rank, sid in enumerate(seqs, start=1):
            slot = slot_of[sid]
            info = by_seq.loc[sid]
            for acc in meta["all_acc"][slot]:
                rows.append({
                    "round": rnd,
                    "rank_in_round": rank,
                    "seq_id": sid,
                    "db_accession": acc,
                    "af_id": f"AF-{acc}-F1",
                    "representative_accession": meta["rep_acc"][slot],
                    "organism_scientific": meta["organism"][slot],
                    "length": int(meta["length"][slot]),
                    "plddt": float(info.plddt),
                    "score": float(info.score),
                    "min_dist": float(info.min_dist),
                    "avg_dist": float(info.avg_dist),
                })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "selected_accessions.tsv", sep="\t", index=False)
    seqs = table.drop_duplicates("seq_id")
    seqs.to_csv(OUT / "selected_sequences.tsv", sep="\t", index=False)
    af_ids = [f"AF-{acc}-F1" for acc in seqs.representative_accession]
    (OUT / "selected_af_ids.txt").write_text("\n".join(af_ids) + "\n")
    (OUT / "selected_seq_ids.txt").write_text("\n".join(seqs.seq_id.astype(str)) + "\n")
    print(f"selected_sequences {seqs.seq_id.nunique():,}  selected_accessions {len(table):,}", flush=True)
    return table


def save_round(rnd, min_d, avg_d, score, picked, meta, local_slots):
    folder = OUT / f"round_{rnd:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "min_dist.npy", min_d)
    np.save(folder / "avg_dist.npy", avg_d)
    np.save(folder / "score.npy", score)
    np.save(folder / "picked.npy", np.asarray(picked, dtype=np.int64))
    seqs = [meta["seq_id"][int(i)] for i in local_slots]
    (folder / "selected_seq_ids.txt").write_text("\n".join(seqs) + "\n")
    pd.DataFrame({
        "seq_id": seqs,
        "plddt": [float(meta["plddt"][int(i)]) for i in local_slots],
        "score": [float(score[int(j)]) for j in picked],
        "min_dist": [float(min_d[int(j)]) for j in picked],
        "avg_dist": [float(avg_d[int(j)]) for j in picked],
    }).to_csv(folder / "selected_scores.tsv", sep="\t", index=False)


def mark_done(rnd):
    (OUT / f"round_{rnd:03d}" / "done").write_text("done\n")


def main():
    nthreads = threads()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "running.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise SystemExit("selection already running")
    try:
        run_selection(nthreads)
    finally:
        lock.rmdir()


def run_selection(nthreads):
    print(f"threads {nthreads}", flush=True)
    rep, accs = load_pool()
    print("loading plant embeddings", flush=True)
    plant_emb, plant_index = pl.load_subset(AF_DIRS, set(rep.seq_id))
    print(f"plant embeddings {plant_emb.shape}", flush=True)
    meta = align_meta(rep, accs, plant_index)
    print("loading PDB embeddings", flush=True)
    pdb_emb, _pdb_index = cd.load_emb(PDB_DIRS)
    print(f"pdb embeddings {pdb_emb.shape}", flush=True)
    cap = len(pdb_emb) + TARGET
    library = np.empty((cap, plant_emb.shape[1]), dtype=np.float32)
    library[:len(pdb_emb)] = pdb_emb
    n_library = len(pdb_emb)
    del pdb_emb

    done = completed_rounds()
    alive = np.ones(len(plant_emb), dtype=bool)
    for rnd in range(done):
        slots = chosen_slots(meta, rnd)
        alive[slots] = False
        library[n_library:n_library + len(slots)] = plant_emb[slots]
        n_library += len(slots)
        print(f"resume round {rnd} selected {len(slots)} library {n_library:,}", flush=True)
    if done:
        write_tables(meta)

    while done < ROUNDS and int(alive.sum()) > 0 and int((~alive).sum()) < TARGET:
        take = min(PER_ROUND, TARGET - int((~alive).sum()), int(alive.sum()))
        print(f"round {done} take {take} remaining {int(alive.sum()):,}", flush=True)
        slots = np.flatnonzero(alive)
        block = plant_emb[slots]
        min_d = pairwise_min(block, library[:n_library])
        avg_d = pairwise_mean(block, block)
        score = score_rows(min_d, avg_d, meta["plddt"][slots])
        if not np.isfinite(score).any():
            raise SystemExit("every score was non-finite")
        picked = np.argsort(-score)[:take]
        local_slots = slots[picked]
        xlim, ylim = frozen_limits(min_d, avg_d)
        save_round(done, min_d, avg_d, score, picked, meta, local_slots)
        try:
            plot_round(done, min_d, avg_d, picked, xlim, ylim)
        except Exception as exc:
            (OUT / f"round_{done:03d}" / "plot_error.txt").write_text(repr(exc) + "\n")
            print(f"plot_error round {done} {exc}", flush=True)
        mark_done(done)
        (OUT / "PROGRESS").write_text(f"round {done + 1} of {ROUNDS}\n")
        alive[local_slots] = False
        library[n_library:n_library + len(local_slots)] = plant_emb[local_slots]
        n_library += len(local_slots)
        done += 1
        write_tables(meta)
        print(f"ROUND_DONE {done} selected {(np.logical_not(alive)).sum()} library {n_library:,}", flush=True)

    table = write_tables(meta)
    n_selected = int(table.seq_id.nunique()) if len(table) else 0
    if n_selected < TARGET and int(alive.sum()) > 0:
        raise SystemExit(f"stopped at {n_selected} selected with sequences still remaining")
    (OUT / "SELECT_DONE").write_text(
        f"selected_sequences {n_selected}\nselected_accessions {len(table)}\n"
    )
    print("SELECT_DONE", flush=True)


if __name__ == "__main__":
    main()
