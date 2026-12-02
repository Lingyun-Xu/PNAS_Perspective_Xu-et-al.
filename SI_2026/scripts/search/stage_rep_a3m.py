#!/usr/bin/env python3
"""Decompress representative alignments and write HHsearch shards."""
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
RAW = ROOT / "campaign" / "search_reps" / "raw"
A3M = ROOT / "campaign" / "search_reps" / "a3m"
PENDING = ROOT / "campaign" / "search_reps" / "shards" / "pending"


def main():
    reps = pd.read_csv(ROOT / "campaign" / "search_reps" / "reps.tsv", sep="\t")
    queries = pd.read_parquet(ROOT / "af_queries.parquet", columns=["db_accession", "seq_id"])
    queries["db_accession"] = queries.db_accession.astype(str)
    queries = queries.drop_duplicates("db_accession")
    seq = dict(zip(queries.db_accession, queries.seq_id.astype(str)))
    A3M.mkdir(parents=True, exist_ok=True)
    written = missing = 0
    rows = []
    for acc, cid, afid in zip(reps.db_accession.astype(str), reps.rep_id.astype("int64"), reps.afdb_entry_id.astype(str)):
        src = RAW / "a3m" / f"{int(cid) % 1000:03d}" / f"{int(cid)}.deflate"
        dest = A3M / f"{acc}.a3m"
        if not dest.exists() or dest.stat().st_size < 20:
            if not src.exists():
                missing += 1
                continue
            text = zlib.decompress(src.read_bytes(), -15)
            if not text.lstrip().startswith(b">") and not text.lstrip().startswith(b"#"):
                missing += 1
                continue
            tmp = dest.with_suffix(".a3m.partial")
            tmp.write_bytes(text)
            tmp.replace(dest)
        written += 1
        rows.append((acc, seq.get(acc, ""), afid if afid.startswith("AF-") else f"AF-{acc}-F1"))
        if written % 1000 == 0:
            print(f"a3m {written:,}", flush=True)
    print(f"a3m {written:,} missing {missing}", flush=True)
    if written < 25000:
        raise SystemExit("too few alignments staged")
    if PENDING.exists():
        for old in PENDING.glob("*.tsv"):
            old.unlink()
    PENDING.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), 100):
        shard = PENDING / f"shard_{start:05d}.tsv"
        with shard.open("w") as handle:
            handle.write("db_accession\tseq_id\taf_id\n")
            for row in rows[start:start + 100]:
                handle.write("\t".join(row) + "\n")
    (ROOT / "campaign" / "search_reps" / "A3M_STAGED").write_text(f"queries {written}\nmissing {missing}\n")
    print(f"A3M_STAGED {written}", flush=True)


if __name__ == "__main__":
    main()
