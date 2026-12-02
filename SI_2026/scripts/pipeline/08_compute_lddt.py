"""lDDT-Cα + same-residue mean pLDDT + Kabsch Cα-RMSD. Resume-safe TSV."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/path/to/server_data/sifts_accuracy")
AF_CA = ROOT / "af_ca"
PDB_CA = ROOT / "pdb_ca"
THRESH = (0.5, 1.0, 2.0, 4.0)
CUTOFF = 15.0
MIN_CA = 50
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def npz_pdb(pdb, chain, acc):
    return PDB_CA / f"{pdb.lower()}_{chain}_{acc}.npz".replace("/", "-")


def lddt_ca(pred, ref, cutoff=CUTOFF, thresholds=THRESH):
    """Per-residue lDDT-Cα; residues with no neighbour get nan."""
    n = len(ref)
    d_ref = np.sqrt(((ref[:, None, :] - ref[None, :, :]) ** 2).sum(-1))
    d_pred = np.sqrt(((pred[:, None, :] - pred[None, :, :]) ** 2).sum(-1))
    scores = np.full(n, np.nan, dtype=np.float32)
    idx = np.arange(n)
    for i in range(n):
        mask = (d_ref[i] < cutoff) & (idx != i)
        if not mask.any():
            continue
        diff = np.abs(d_pred[i, mask] - d_ref[i, mask])
        scores[i] = np.mean([(diff < t).mean() for t in thresholds])
    return scores


def kabsch_rmsd(p, q):
    pc = p - p.mean(0)
    qc = q - q.mean(0)
    c = pc.T @ qc
    v, _, wt = np.linalg.svd(c)
    d = np.ones(3)
    if np.linalg.det(v) * np.linalg.det(wt) < 0:
        d[-1] = -1.0
    rot = pc @ (v * d) @ wt
    return float(np.sqrt(np.mean(np.sum((rot - qc) ** 2, axis=1))))


def score_one(row):
    acc, pdb, chain = row.db_accession, str(row.PDB).lower(), str(row.CHAIN)
    af_p = AF_CA / f"{acc}.npz"
    pdb_p = npz_pdb(pdb, chain, acc)
    if not af_p.exists():
        return {"db_accession": acc, "status": "no_af_ca"}
    if not pdb_p.exists():
        return {"db_accession": acc, "status": "no_pdb_ca"}
    af = np.load(af_p)
    ex = np.load(pdb_p)
    au, ax, ap = af["unp"], af["xyz"], af["plddt"]
    eu, exyz = ex["unp"], ex["xyz"]
    amap = {int(u): i for i, u in enumerate(au)}
    emap = {int(u): i for i, u in enumerate(eu)}
    shared = sorted(set(amap) & set(emap))
    n = len(shared)
    if n < MIN_CA:
        return {"db_accession": acc, "status": f"few_ca:{n}", "n_ca": n}
    ia = np.array([amap[u] for u in shared])
    ie = np.array([emap[u] for u in shared])
    pred, ref = ax[ia], exyz[ie]
    per = lddt_ca(pred, ref)
    ok = np.isfinite(per)
    if ok.sum() < MIN_CA:
        return {"db_accession": acc, "status": f"few_lddt:{int(ok.sum())}", "n_ca": n}
    pld = ap[ia]
    pld_ok = np.isfinite(pld)
    rec = {
        "db_accession": acc,
        "status": "ok",
        "n_ca": n,
        "n_lddt": int(ok.sum()),
        "lddt_ca": float(per[ok].mean()),
        "plddt_mapped": float(pld[pld_ok].mean()) if pld_ok.any() else np.nan,
        "rmsd_ca": kabsch_rmsd(pred, ref),
        "plddt_global": float(row.plddt_global) if row.plddt_global == row.plddt_global else np.nan,
        "tax_group7": row.tax_group7,
        "proteome": getattr(row, "proteome", ""),
        "PDB": pdb,
        "CHAIN": chain,
        "n_obs": row.n_obs,
        "emethod": getattr(row, "emethod", ""),
    }
    return rec


COLS = ["db_accession", "status", "n_ca", "n_lddt", "lddt_ca", "plddt_mapped", "rmsd_ca",
        "plddt_global", "tax_group7", "proteome", "PDB", "CHAIN", "n_obs", "emethod"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "jobs.tsv"))
    ap.add_argument("--out", default=str(ROOT / "lddt/lddt_primary.tsv"))
    ap.add_argument("--min-ok", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(args.jobs, sep="\t")
    done = set()
    if out.exists() and out.stat().st_size > 0:
        prev = pd.read_csv(out, sep="\t")
        ok = prev[prev.status.astype(str) == "ok"] if "status" in prev.columns else prev.iloc[0:0]
        done = set(ok.db_accession.astype(str))
        tmp = out.with_suffix(".tsv.tmp")
        ok.to_csv(tmp, sep="\t", index=False)
        tmp.replace(out)
        log(f"resume {len(done):,} ok; retrying {len(prev) - len(done):,}")
    n_ok = 0
    write_header = not out.exists() or out.stat().st_size == 0
    with open(out, "a", newline="") as fh:
        if write_header:
            fh.write("\t".join(COLS) + "\n")
        for i, row in enumerate(jobs.itertuples(index=False), 1):
            if str(row.db_accession) in done:
                continue
            rec = score_one(row)
            line = "\t".join("" if rec.get(c) is None or (isinstance(rec.get(c), float) and np.isnan(rec.get(c)))
                             else str(rec.get(c, "")) for c in COLS)
            fh.write(line + "\n")
            fh.flush()
            if rec.get("status") == "ok":
                n_ok += 1
            if i % 200 == 0:
                log(f"{i}/{len(jobs)} this-run-ok {n_ok}")
    tab = pd.read_csv(out, sep="\t")
    n_ok_all = int((tab.status == "ok").sum())
    log(f"done {out} rows {len(tab):,} ok {n_ok_all:,}\n{tab.status.value_counts().to_string()}")
    if args.min_ok and n_ok_all < args.min_ok:
        raise SystemExit(f"PILOT_FAILED ok={n_ok_all} < {args.min_ok}")


if __name__ == "__main__":
    main()
