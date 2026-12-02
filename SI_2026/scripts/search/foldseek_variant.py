#!/usr/bin/env python3
"""Foldseek target databases and searches for the PDB-only and PDB-minus-pdb3825 variants.

  python foldseek_variant.py db pdbonly      createdb + createindex from the September 2026 mmCIF tree
  python foldseek_variant.py db minus3825    subset of pdbonly without chains of pdb3825 sequences
  python foldseek_variant.py search <v>      easy-search of the leftover plant queryDB (same options as before)
"""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BIN, CAMP, chain_map, check_variant, foldseek_embed_ids, pdb3825_ids  # noqa: E402

FOLDSEEK = BIN / "foldseek"
MMCIF = CAMP / "foldseek" / "pdb_mmcif"
QUERY = CAMP / "foldseek" / "queryDB"


def run(cmd):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True)


def build_pdbonly(fs):
    raw = fs / "target_raw"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    cif = sorted(MMCIF.glob("*.cif.gz"))
    if len(cif) < 250000:
        raise SystemExit(f"only {len(cif)} mmCIF files")
    for path in cif:
        (raw / path.name).symlink_to(path.resolve())
    run([str(FOLDSEEK), "createdb", str(raw), str(fs / "targetDB"), "--threads", "8"])


def build_minus(fs):
    src = CAMP / "foldseek_pdbonly"
    if not (src / "TARGET_DB_DONE").exists():
        raise SystemExit("pdbonly target DB is not built yet")
    recent = pdb3825_ids()
    by_chain, by_entry = chain_map()
    keep, dropped, unmapped = [], 0, 0
    lookup = []
    for line in (src / "targetDB.lookup").read_text().splitlines():
        key, name = line.split("\t")[:2]
        eids = foldseek_embed_ids(name, by_chain, by_entry)
        if not eids:
            unmapped += 1
        if any(e in recent for e in eids):
            dropped += 1
            continue
        keep.append(key)
        lookup.append(line)
    (fs / "keep_keys.txt").write_text("\n".join(keep) + "\n")
    print(f"target chains kept {len(keep):,} dropped_pdb3825 {dropped:,} unmapped_kept {unmapped:,}", flush=True)
    if not 9000 <= dropped <= 20000:
        raise SystemExit(f"unexpected number of dropped pdb3825 chains: {dropped}")
    for suffix in ("", "_ss", "_ca", "_h"):
        run([str(FOLDSEEK), "createsubdb", str(fs / "keep_keys.txt"), str(src / f"targetDB{suffix}"),
             str(fs / f"targetDB{suffix}"), "--subdb-mode", "0"])
    (fs / "targetDB.lookup").write_text("\n".join(lookup) + "\n")


def build(variant):
    fs = CAMP / f"foldseek_{variant}"
    if (fs / "TARGET_DB_DONE").exists():
        print("target db already built", flush=True)
        return
    fs.mkdir(parents=True, exist_ok=True)
    for path in fs.glob("targetDB*"):
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    build_pdbonly(fs) if variant == "pdbonly" else build_minus(fs)
    tmp = fs / "tmp_createindex"
    tmp.mkdir(exist_ok=True)
    run([str(FOLDSEEK), "createindex", str(fs / "targetDB"), str(tmp), "--threads", "8"])
    shutil.rmtree(tmp, ignore_errors=True)
    n = sum(1 for _ in (fs / "targetDB.index").open())
    (fs / "TARGET_DB_DONE").write_text(f"chains {n}\n")
    print(f"TARGET_DB_DONE chains {n:,}", flush=True)


def search(variant):
    fs = CAMP / f"foldseek_{variant}"
    out = fs / "search" / f"plant_vs_{variant}"
    if (fs / "FOLDSEEK_SEARCH_DONE").exists():
        print("search already done", flush=True)
        return
    if not (fs / "TARGET_DB_DONE").exists():
        raise SystemExit("target DB missing")
    tmp = fs / "search" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    run([str(FOLDSEEK), "easy-search", str(QUERY), str(fs / "targetDB"), str(out), str(tmp),
         "--threads", "8", "-e", "0.001", "--max-seqs", "20",
         "--format-output", "query,target,fident,alnlen,evalue,bits,qcov,tcov"])
    shutil.rmtree(tmp, ignore_errors=True)
    (fs / "FOLDSEEK_SEARCH_DONE").write_text(f"{out}\n")
    print("FOLDSEEK_SEARCH_DONE", flush=True)


if __name__ == "__main__":
    step, variant = sys.argv[1], check_variant(sys.argv[2])
    {"db": build, "search": search}[step](variant)
