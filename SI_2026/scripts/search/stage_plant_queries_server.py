#!/usr/bin/env python3
"""Extract plant Foldseek query CIFs from AFDB v6 tars already on the analysis server.

Keeps structures on /path/to/server_data (not the cluster home). Reads the remaining
Viridiplantae accessions from a prepared list file.
"""
import gzip
import shutil
import tarfile
from pathlib import Path

ACC_LIST = Path("/path/to/server_data/foldseek_plants/remain_accessions.txt")
OUT = Path("/path/to/server_data/foldseek_plants/query_cif")
TARS = [
    Path("/path/to/server_data/afdb_v6/tars/UP000006548_3702_ARATH_v6.tar"),
    Path("/path/to/server_data/afdb_v6/tars/UP000008827_3847_SOYBN_v6.tar"),
    Path("/path/to/server_data/afdb_v6/tars/UP000059680_39947_ORYSJ_v6.tar"),
    Path("/path/to/server_data/afdb_v6/tars/UP000007305_4577_MAIZE_v6.tar"),
    Path("/path/to/server_data/afdb_v6/swissprot/tars/swissprot_cif_v6.tar"),
]


def main():
    want = {line.strip() for line in ACC_LIST.read_text().splitlines() if line.strip()}
    print(f"want {len(want):,}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # AF-{acc}-F1.cif.gz -> accession between AF- and -F1
    have = set()
    for p in OUT.glob("AF-*-F1.cif.gz"):
        if p.stat().st_size <= 1000:
            continue
        name = p.name
        if name.startswith("AF-") and name.endswith("-F1.cif.gz"):
            have.add(name[3:-10])
    missing = want - have
    print(f"already {len(have):,} missing {len(missing):,}", flush=True)
    if not missing:
        (OUT.parent / "QUERY_CIF_STAGED").write_text(f"{len(have)}\n")
        print("QUERY_CIF_STAGED", flush=True)
        return

    found = 0
    for tar_path in TARS:
        if not missing:
            break
        if not tar_path.exists():
            print(f"missing tar {tar_path}", flush=True)
            continue
        print(f"== {tar_path.name} remaining {len(missing):,}", flush=True)
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                base = Path(member.name).name
                # AF-ACC-F1-model_v6.cif.gz
                if not (base.startswith("AF-") and base.endswith("-F1-model_v6.cif.gz")):
                    continue
                acc = base[3 : -len("-F1-model_v6.cif.gz")]
                if acc not in missing:
                    continue
                dest = OUT / f"AF-{acc}-F1.cif.gz"
                src = tf.extractfile(member)
                if src is None:
                    continue
                tmp = dest.with_suffix(".cif.gz.partial")
                with tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if tmp.stat().st_size > 1000:
                    # ensure gzip-readable; some archives store already-gzipped
                    tmp.replace(dest)
                    missing.discard(acc)
                    found += 1
                    if found % 500 == 0:
                        print(f"extracted {found:,} still_missing {len(missing):,}", flush=True)
                else:
                    tmp.unlink(missing_ok=True)
        print(f"after {tar_path.name} missing {len(missing):,}", flush=True)

    have = sum(1 for p in OUT.glob("AF-*-F1.cif.gz") if p.stat().st_size > 1000)
    print(f"have {have:,} still_missing {len(missing):,}", flush=True)
    if missing:
        (OUT.parent / "missing_accessions.txt").write_text("\n".join(sorted(missing)) + "\n")
    if have >= int(0.95 * len(want)):
        (OUT.parent / "QUERY_CIF_STAGED").write_text(f"{have} of {len(want)}\n")
        print("QUERY_CIF_STAGED", flush=True)
    else:
        raise SystemExit(f"only staged {have} of {len(want)}")


if __name__ == "__main__":
    main()
