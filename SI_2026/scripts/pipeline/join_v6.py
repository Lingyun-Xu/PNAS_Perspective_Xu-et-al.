"""Combine per-tar parts, add raw MSA depth from msa_depths.csv, superkingdom and Swiss-Prot flag.

Default output: /path/to/server_data/afdb_v6/AF2_48_proteomes_v6.parquet
Swiss-Prot:     python join_v6.py --parts /path/to/server_data/afdb_v6/swissprot/parts \
                    --out /path/to/server_data/afdb_v6/AF2_swissprot_v6.parquet --summary-by organism_scientific
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path("/path/to/server_data/afdb_v6")
MSA_CSV = BASE / "msa_depths.csv"
SPECIES_CSV = BASE / "scripts" / "AF2_unique_species_find_what_they_are_shortenedagain_082524.csv"
ORGANISM_ALIASES = {
    "Nocardia brasiliensis (strain ATCC 700358 / HUJEG-1)": "Nocardia brasiliensis ATCC 700358",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=Path, default=BASE / "parts")
    ap.add_argument("--out", type=Path, default=BASE / "AF2_48_proteomes_v6.parquet")
    ap.add_argument("--summary-by", default="proteome_tar")
    args = ap.parse_args()

    t0 = time.time()
    part_files = sorted(args.parts.glob("*.parquet"))
    table = pa.concat_tables([pq.read_table(p) for p in part_files])
    print(f"{table.num_rows} entries from {len(part_files)} parts", flush=True)

    # msa_depths.csv rows are "<UniProt accession>,<depth>" with no header (despite the README
    # describing AFDB entry IDs); AF-...-F1 style keys are also accepted in case that changes.
    ids = table.column("afdb_entry_id").to_pylist()
    accs = table.column("db_accession").to_pylist()
    wanted = set(ids) | set(a for a in accs if a)
    depth = {}
    with open(MSA_CSV, newline="") as fh:
        for n, line in enumerate(fh):
            key, _, value = line.rstrip("\n").partition(",")
            value = value.strip()
            if not value.isdigit():
                print(f"  skipping non-numeric line {n}: {line.strip()[:80]!r}", flush=True)
                continue
            if key in wanted:
                depth[key] = int(value)
            if n % 50_000_000 == 0 and n:
                print(f"  msa_depths.csv: {n:,} lines, {len(depth):,} matched", flush=True)
    msa = [depth.get(e, depth.get(a)) for e, a in zip(ids, accs)]
    n_hit = sum(v is not None for v in msa)
    print(f"msa_depths.csv: depth found for {n_hit:,} of {len(ids):,} entries", flush=True)
    table = table.append_column("msa_raw_depth", pa.array(msa, type=pa.int32()))

    accs = table.column("db_accession").to_pylist()
    codes = table.column("db_code").to_pylist()
    table = table.append_column("is_swissprot", pa.array(
        [None if not (a and c) else not c.startswith(a + "_") for a, c in zip(accs, codes)],
        type=pa.bool_()))

    sk = pd.read_csv(SPECIES_CSV, encoding="latin-1")
    sk.columns = [c.strip() for c in sk.columns]
    sk_map = {str(a).strip(): str(b).replace("\xa0", " ").strip()
              for a, b in zip(sk["cleaned_species"], sk["superkindom"])}
    for v6_name, csv_name in ORGANISM_ALIASES.items():
        if csv_name in sk_map:
            sk_map[v6_name] = sk_map[csv_name]
    orgs = table.column("organism_scientific").to_pylist()
    table = table.append_column("superkingdom",
                                pa.array([sk_map.get((o or "").strip()) for o in orgs], type=pa.string()))
    unmatched = sorted({o for o in orgs if (o or "").strip() not in sk_map})
    if unmatched:
        print(f"{len(unmatched)} organisms without a superkingdom label, e.g.:", unmatched[:30], flush=True)

    pq.write_table(table, args.out, compression="zstd")
    df = table.select([args.summary_by, "superkingdom", "plddt_global", "msa_raw_depth",
                       "is_swissprot", "parse_error"]).to_pandas()
    summary = df.groupby(args.summary_by).agg(
        entries=("plddt_global", "size"),
        superkingdom=("superkingdom", "first"),
        median_plddt=("plddt_global", "median"),
        median_msa_depth=("msa_raw_depth", "median"),
        msa_missing=("msa_raw_depth", lambda s: int(s.isna().sum())),
        swissprot=("is_swissprot", lambda s: int(s.fillna(False).sum())),
        parse_errors=("parse_error", lambda s: int(s.notna().sum())),
    ).sort_values("entries", ascending=False)
    summary_csv = args.out.with_name(args.out.stem + "_summary.csv")
    summary.to_csv(summary_csv)
    print(summary.head(60).to_string(), flush=True)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e9:.2f} GB) and {summary_csv} "
          f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
