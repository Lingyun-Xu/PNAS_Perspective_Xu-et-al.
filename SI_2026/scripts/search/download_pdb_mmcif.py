#!/usr/bin/env python3
"""Download experimental PDB coordinate files (mmCIF.gz only) for Foldseek.

Uses RCSB divided paths. Existing files larger than 1 KB are kept.
"""
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
OUT = ROOT / "campaign" / "foldseek" / "pdb_mmcif"
IDS = ROOT / "campaign" / "foldseek" / "pdb_ids.txt"


def url_for(pdb_id):
    mid = pdb_id[1:3]
    return f"https://files.rcsb.org/pub/pdb/data/structures/divided/mmCIF/{mid}/{pdb_id}.cif.gz"


def download(pdb_id):
    dest = OUT / f"{pdb_id}.cif.gz"
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    partial = OUT / f"{pdb_id}.cif.gz.partial"
    for attempt in range(5):
        proc = subprocess.run(
            ["curl", "-L", "--max-time", "90", "-o", str(partial), "-w", "%{http_code}", url_for(pdb_id)],
            capture_output=True, text=True,
        )
        code = (proc.stdout or "").strip()
        ok = code == "200" and partial.exists() and partial.stat().st_size > 1000
        if ok:
            partial.replace(dest)
            return True
        if partial.exists():
            partial.unlink()
        time.sleep(2 + attempt)
    return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = [line.strip() for line in IDS.read_text().splitlines() if line.strip()]
    todo = [i for i in ids if not (OUT / f"{i}.cif.gz").exists() or (OUT / f"{i}.cif.gz").stat().st_size <= 1000]
    print(f"need {len(todo):,} of {len(ids):,}", flush=True)
    ok = len(ids) - len(todo)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(download, i): i for i in todo}
        for done, future in enumerate(as_completed(futures), start=1):
            ok += int(bool(future.result()))
            if done % 500 == 0 or done == len(todo):
                print(f"mmcif {ok:,} of {len(ids):,} (+{done:,} this pass)", flush=True)
    print(f"PDB_MMCIF_DONE {ok} of {len(ids)}", flush=True)
    if ok >= int(0.95 * len(ids)):
        (ROOT / "campaign" / "foldseek" / "PDB_MMCIF_DONE").write_text(f"{ok}\n")


if __name__ == "__main__":
    main()
