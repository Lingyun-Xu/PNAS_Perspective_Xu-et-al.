"""AIUPred (v3, single-sequence) disorder for every protein in the AFDB v6 proteome parts.

Reads /path/to/server_data/afdb_v6/parts/*.parquet (one per proteome), writes one part per proteome to
/path/to/server_data/disorder/aiupred_parts/, then merges them into /path/to/server_data/disorder/disorder_aiupred.parquet.
Runs on the GPU in one process; rerunning skips finished proteomes.

Usage (adopt env): python run_aiupred.py [--only SUBSTRING] [--test N] [--merge-only]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

IN_DIR = Path("/path/to/server_data/afdb_v6/parts")
OUT_DIR = Path("/path/to/server_data/disorder/aiupred_parts")
MERGED = Path("/path/to/server_data/disorder/disorder_aiupred.parquet")
THRESH = 0.5
MIN_IDR = 30
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
SUBST = {"U": "C", "O": "K", "B": "N", "Z": "Q", "J": "L"}

SCHEMA = pa.schema([
    ("afdb_entry_id", pa.string()),
    ("disorder_per_residue", pa.list_(pa.float32())),
    ("length", pa.int32()),
    ("length_matches_plddt", pa.bool_()),
    ("frac_disordered", pa.float32()),
    ("mean_disorder", pa.float32()),
    ("n_idr_30", pa.int16()),
    ("longest_idr", pa.int32()),
    ("frac_ordered_residues", pa.float32()),
    ("plddt_all", pa.float32()),
    ("plddt_ordered", pa.float32()),
    ("plddt_disordered", pa.float32()),
    ("n_nonstandard", pa.int32()),
    ("disorder_error", pa.string()),
])


def runs_above(mask):
    """Lengths of consecutive True runs."""
    if not mask.any():
        return np.array([], dtype=int)
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def score(predictor, entry, seq, plddt):
    rec = {"afdb_entry_id": entry, "disorder_error": None}
    try:
        clean = "".join(SUBST.get(c, c) for c in seq)
        rec["n_nonstandard"] = sum(c not in STANDARD for c in clean)
        clean = "".join(c if c in STANDARD else "G" for c in clean)
        s = np.asarray(predictor.predict_disorder(clean), dtype=np.float32)
        plddt = np.asarray(plddt if plddt is not None else [], dtype=np.float32)
        rec["disorder_per_residue"] = s.tolist()
        rec["length"] = len(s)
        rec["length_matches_plddt"] = len(plddt) == len(s)
        dis = s > THRESH
        runs = runs_above(dis)
        rec["frac_disordered"] = float(dis.mean())
        rec["mean_disorder"] = float(s.mean())
        rec["n_idr_30"] = int((runs >= MIN_IDR).sum())
        rec["longest_idr"] = int(runs.max()) if runs.size else 0
        rec["frac_ordered_residues"] = float((~dis).mean())
        if rec["length_matches_plddt"] and plddt.size:
            rec["plddt_all"] = float(plddt.mean())
            rec["plddt_ordered"] = float(plddt[~dis].mean()) if (~dis).any() else None
            rec["plddt_disordered"] = float(plddt[dis].mean()) if dis.any() else None
    except Exception as e:
        rec["disorder_error"] = f"{type(e).__name__}: {e}"
    return rec


def process_part(path, predictor, test=None):
    out = OUT_DIR / path.name
    if out.exists() and not test:
        return f"skip {path.name}"
    t0 = time.time()
    t = pq.read_table(path, columns=["afdb_entry_id", "AAseq_one_letter_code", "plddt_per_residue"])
    items = [(i, s, p) for i, s, p in zip(t.column(0).to_pylist(), t.column(1).to_pylist(),
                                          t.column(2).to_pylist()) if s]
    if test:
        items = items[:test]
    recs = [score(predictor, *it) for it in items]
    table = pa.table({n: [r.get(n) for r in recs] for n in SCHEMA.names}, schema=SCHEMA)
    if test:
        return table
    tmp = out.with_suffix(".parquet.part")
    pq.write_table(table, tmp, compression="zstd")
    tmp.rename(out)
    n_err = sum(r["disorder_error"] is not None for r in recs)
    n_mis = sum(r.get("length_matches_plddt") is False for r in recs)
    return (f"done {path.name}: {len(recs)} proteins, {n_err} errors, "
            f"{n_mis} length mismatches, {time.time() - t0:.0f}s")


def merge():
    parts = sorted(OUT_DIR.glob("*.parquet"))
    table = pa.concat_tables([pq.read_table(p) for p in parts])
    pq.write_table(table, MERGED, compression="zstd")
    print(f"merged {len(parts)} parts, {table.num_rows} proteins -> {MERGED}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--test", type=int, default=None)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        merge()
        return
    from aiupred import AIUPred
    predictor = AIUPred()
    parts = sorted(IN_DIR.glob("*.parquet"), key=lambda p: p.stat().st_size)
    if args.only:
        parts = [p for p in parts if args.only in p.name]
    for p in parts:
        res = process_part(p, predictor, args.test)
        if args.test:
            df = res.to_pandas().drop(columns=["disorder_per_residue"])
            print(df.describe(include="all").T.to_string())
            print(df.head(3).to_string())
            return
        print(time.strftime("%H:%M:%S"), res, flush=True)
    merge()


if __name__ == "__main__":
    main()
