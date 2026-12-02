"""Download PDBe updated mmCIF, keep Cα+SIFTS npz only, 4 connections. Resume-safe."""
import argparse
import gzip
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cif_ca import parse_atom_site_ca

ROOT = Path("/path/to/server_data/sifts_accuracy")
OUT = ROOT / "pdb_ca"
TMP = ROOT / "pdb_tmp"
HEADERS = {"User-Agent": "sifts-lddt/1.0 (academic; AFDB v6 calibration)"}
URLS = [
    "https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb}_updated.cif.gz",
    "https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb}_updated.cif",
    "https://files.rcsb.org/download/{PDB}.cif.gz",
]
BPS = 2_000_000
MAX_WORKERS = 4
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def npz_path(pdb, chain, acc):
    safe = f"{pdb}_{chain}_{acc}".replace("/", "-")
    return OUT / f"{safe}.npz"


def save_ca(pdb, chain, acc, rows):
    by = {}
    acc0 = acc.split("-")[0]
    for r in rows:
        unp = r["unp"]
        if unp is None:
            continue
        if r["chain"] != chain:
            continue
        if r["acc"] and r["acc"] != acc0:
            continue
        if unp not in by:
            by[unp] = r["xyz"]
    if len(by) < 30:
        return len(by)
    unp = np.fromiter(sorted(by), dtype=np.int32)
    xyz = np.array([by[u] for u in unp], dtype=np.float32)
    dest = npz_path(pdb, chain, acc)
    # savez appends .npz unless the path already ends in .npz.
    tmp = dest.with_name(dest.stem + ".tmp.npz")
    np.savez_compressed(tmp, unp=unp, xyz=xyz)
    tmp.replace(dest)
    return len(by)


def download(url, dest):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=600) as resp:
        t0, n = time.time(), 0
        with open(dest, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                n += len(chunk)
                elapsed = time.time() - t0
                need = n / BPS
                if need > elapsed:
                    time.sleep(need - elapsed)
    return dest.stat().st_size


def parse_file(path, chains):
    magic = path.read_bytes()[:2]
    opener = gzip.open if magic == b"\x1f\x8b" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        return list(parse_atom_site_ca(fh, want_chains=chains))


def fetch_one(pdb, targets):
    pending = [(c, a) for c, a in targets if not npz_path(pdb, c, a).exists()]
    if not pending:
        return pdb, "skip", 0
    chains = {c for c, _ in pending}
    tmp = TMP / f"{pdb}.cif"
    last = None
    size = 0
    try:
        for tmpl in URLS:
            url = tmpl.format(pdb=pdb.lower(), PDB=pdb.upper())
            try:
                size = download(url, tmp)
                last = None
                break
            except Exception as e:
                last = e
                tmp.unlink(missing_ok=True)
        if last is not None:
            return pdb, f"download:{type(last).__name__}", 0
        rows = parse_file(tmp, chains)
    except Exception as e:
        return pdb, f"parse:{type(e).__name__}:{e}", 0
    finally:
        tmp.unlink(missing_ok=True)
    n_ok, notes = 0, []
    for chain, acc in pending:
        cand = [r for r in rows if r["chain"] == chain]
        n = save_ca(pdb, chain, acc, cand)
        if n >= 30:
            n_ok += 1
        else:
            notes.append(f"{chain}/{acc}:{n}ca")
    status = "ok" if n_ok == len(pending) else (f"partial:{','.join(notes)}" if n_ok else f"noca:{','.join(notes)}")
    return pdb, f"{status} size={size}", n_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "jobs.tsv"))
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(args.jobs, sep="\t")
    groups = defaultdict(list)
    for pdb, chain, acc in zip(jobs.PDB.str.lower(), jobs.CHAIN, jobs.db_accession):
        groups[pdb].append((str(chain), acc))
    todo, skip = [], 0
    for pdb, t in groups.items():
        if any(not npz_path(pdb, c, a).exists() for c, a in t):
            todo.append((pdb, t))
        else:
            skip += 1
    log(f"unique PDB {len(groups):,}; skip {skip:,}; fetch {len(todo):,}; workers {args.workers}")
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_one, pdb, t): pdb for pdb, t in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            pdb, status, n_ok = fut.result()
            if n_ok or status.startswith("skip") or status.startswith("ok"):
                ok += 1
            else:
                fail += 1
            if i % 25 == 0 or (n_ok == 0 and not status.startswith("skip")):
                log(f"{i}/{len(todo)} {pdb} {status}  pdb-ok {ok} pdb-fail {fail}")
    log(f"done pdb fetch pdb-ok {ok} pdb-fail {fail}")


if __name__ == "__main__":
    main()
