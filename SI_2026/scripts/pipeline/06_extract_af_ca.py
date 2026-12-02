"""Stream AFDB v6 proteome tars and write Cα + pLDDT npz for SIFTS-primary jobs. Resume-safe."""
import argparse
import gzip
import re
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cif_ca import parse_atom_site_ca, parse_plddt_local

ROOT = Path("/path/to/server_data/sifts_accuracy")
TAR_DIR = Path("/path/to/server_data/afdb_v6/tars")
OUT = ROOT / "af_ca"
ENTRY_RE = re.compile(r"(AF-[A-Za-z0-9-]+?-F\d+)-model_v(\d+)\.cif\.gz$")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def npz_path(acc):
    return OUT / f"{acc}.npz"


def save_af(acc, start, rows, plddt):
    by = {}
    for r in rows:
        sid = r["seq_id"]
        if sid is None:
            continue
        if sid not in by:
            by[sid] = r["xyz"]
    if not by:
        return False
    seq = np.fromiter(sorted(by), dtype=np.int32)
    xyz = np.array([by[s] for s in seq], dtype=np.float32)
    unp = (int(start) + seq - 1).astype(np.int32)
    pld = np.full(len(seq), np.nan, dtype=np.float32)
    if plddt:
        arr = np.asarray(plddt, dtype=np.float32)
        idx = seq - 1
        ok = (idx >= 0) & (idx < len(arr))
        pld[ok] = arr[idx[ok]]
    dest = npz_path(acc)
    # savez appends .npz unless the path already ends in .npz, so ".npz.tmp" becomes ".npz.tmp.npz".
    tmp = dest.with_name(dest.stem + ".tmp.npz")
    np.savez_compressed(tmp, seq_id=seq, unp=unp, xyz=xyz, plddt=pld)
    tmp.replace(dest)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "jobs.tsv"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(args.jobs, sep="\t")
    jobs = jobs.drop_duplicates("db_accession")
    need = jobs[~jobs.db_accession.map(lambda a: npz_path(a).exists())]
    log(f"jobs {len(jobs):,}; already have {len(jobs) - len(need):,}; to extract {len(need):,}")
    if need.empty:
        log("nothing to do")
        return
    start_of = dict(zip(jobs.db_accession, jobs.uniprot_start.fillna(1).astype(int)))
    wanted = defaultdict(dict)  # tar -> {entry_id: acc}
    for acc, entry, tar in zip(need.db_accession, need.afdb_entry_id, need.proteome_tar):
        wanted[tar][entry] = acc
    n_ok = n_miss = 0
    for tar_name, entries in wanted.items():
        path = TAR_DIR / tar_name
        if not path.exists():
            alts = list(TAR_DIR.glob(f"*{Path(tar_name).name}"))
            if alts:
                path = alts[0]
            else:
                log(f"MISSING tar {tar_name}")
                n_miss += len(entries)
                continue
        still = dict(entries)
        log(f"{path.name}: want {len(still)}")
        with tarfile.open(path, "r|") as tar:
            for member in tar:
                if not still:
                    break
                m = ENTRY_RE.search(member.name)
                if not m:
                    continue
                entry = m.group(1)
                acc = still.get(entry)
                if acc is None:
                    continue
                blob = tar.extractfile(member).read()
                text = gzip.decompress(blob).decode("utf-8", "replace")
                rows = list(parse_atom_site_ca(text.splitlines()))
                pld = parse_plddt_local(text)
                if save_af(acc, start_of.get(acc, 1), rows, pld):
                    n_ok += 1
                else:
                    n_miss += 1
                    log(f"no Cα {acc} {entry}")
                del still[entry]
                del text, blob, rows
        if still:
            log(f"not in tar {path.name}: {len(still)}")
            n_miss += len(still)
        log(f"progress ok {n_ok:,} miss {n_miss:,}")
    log(f"done extract ok {n_ok:,} miss {n_miss:,}")


if __name__ == "__main__":
    main()
