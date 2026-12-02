"""Stream AFDB proteome tars (no unpacking) and extract per-entry fields from mmCIF.

One parquet part is written per tar in OUT/parts/. Rerunning skips finished parts.
Usage: python extract_v6.py [--workers N] [--only NAME_SUBSTRING]
"""
import argparse
import gzip
import re
import sys
import tarfile
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TAR_DIR = Path("/path/to/server_data/afdb_v6/tars")
OUT_DIR = Path("/path/to/server_data/afdb_v6/parts")

TOKEN_RE = re.compile(r"'(?:[^']|'(?=\S))*'|\"(?:[^\"]|\"(?=\S))*\"|\S+")

SINGLE_KEYS = {
    "_struct_ref_seq.pdbx_PDB_id_code": "pdbx_PDB_id_code",
    "_ma_target_ref_db_details.db_accession": "db_accession",
    "_ma_target_ref_db_details.db_code": "db_code",
    "_ma_target_ref_db_details.gene_name": "gene_name",
    "_ma_target_ref_db_details.ncbi_taxonomy_id": "ncbi_taxonomy_id",
    "_ma_target_ref_db_details.organism_scientific": "organism_scientific",
    "_ma_target_ref_db_details.seq_db_sequence_checksum": "seq_db_sequence_checksum",
    "_ma_target_ref_db_details.seq_db_align_begin": "uniprot_start",
    "_ma_target_ref_db_details.seq_db_align_end": "uniprot_end",
    "_ma_target_ref_db_details.seq_db_isoform": "seq_db_isoform",
    "_ma_target_ref_db_details.seq_db_sequence_version_date": "uniprot_sequence_version_date",
    "_entity_poly.pdbx_seq_one_letter_code": "AAseq_one_letter_code",
    "_ma_qa_metric_global.metric_value": "plddt_global",
}
LOOPS = {"_ma_qa_metric_local", "_ma_template_ref_db_details", "_ma_template_details"}
ENTRY_RE = re.compile(r"(AF-[A-Za-z0-9-]+?-F\d+)-model_v(\d+)\.cif\.gz$")


def unquote(tok):
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
        return tok[1:-1]
    return tok


def missing(v):
    return None if v in (None, "?", ".") else v


def parse_cif(text):
    """Return (single-value dict, {loop category: (columns, rows)}) for wanted items."""
    single = {}
    loops = {}
    lines = text.split("\n")
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        if line.startswith("loop_"):
            i += 1
            cols = []
            while i < n and lines[i].startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            cat = cols[0].split(".", 1)[0] if cols else ""
            if cat in LOOPS:
                names = [c.split(".", 1)[1] for c in cols]
                rows = []
                buf = []
                while i < n:
                    ln = lines[i]
                    if ln.startswith(("#", "loop_", "_")) or not ln.strip():
                        break
                    buf.extend(unquote(t) for t in TOKEN_RE.findall(ln))
                    while len(buf) >= len(names):
                        rows.append(buf[:len(names)])
                        buf = buf[len(names):]
                    i += 1
                loops[cat] = (names, rows)
            else:
                while i < n and not lines[i].startswith(("#", "loop_")):
                    i += 1
            continue
        if line.startswith("_"):
            parts = line.split(None, 1)
            key = parts[0]
            if key in SINGLE_KEYS:
                if len(parts) == 2 and parts[1].strip():
                    val = unquote(parts[1].strip())
                else:
                    i += 1
                    nxt = lines[i] if i < n else ""
                    if nxt.startswith(";"):
                        chunks = [nxt[1:].strip()]
                        i += 1
                        while i < n and not lines[i].startswith(";"):
                            chunks.append(lines[i].strip())
                            i += 1
                        val = "".join(chunks)
                    else:
                        val = unquote(nxt.strip())
                single[SINGLE_KEYS[key]] = val
        i += 1
    return single, loops


def summarize(member_name, text):
    single, loops = parse_cif(text)
    m = ENTRY_RE.search(member_name)
    rec = {k: missing(single.get(k)) for k in SINGLE_KEYS.values()}
    rec["afdb_entry_id"] = m.group(1) if m else None
    rec["model_version"] = int(m.group(2)) if m else None
    seq = rec["AAseq_one_letter_code"]
    rec["AAseq_one_letter_code"] = seq.replace(" ", "") if seq else None
    rec["length"] = len(rec["AAseq_one_letter_code"]) if rec["AAseq_one_letter_code"] else None
    for k in ("ncbi_taxonomy_id", "uniprot_start", "uniprot_end"):
        rec[k] = int(rec[k]) if rec[k] is not None else None
    rec["plddt_global"] = float(rec["plddt_global"]) if rec["plddt_global"] is not None else None

    plddt = []
    if "_ma_qa_metric_local" in loops:
        names, rows = loops["_ma_qa_metric_local"]
        j = names.index("metric_value")
        plddt = [float(r[j]) for r in rows]
    arr = np.asarray(plddt, dtype=np.float32)
    rec["plddt_per_residue"] = arr.tolist()
    if arr.size:
        rec["plddt_mean_residue"] = float(arr.mean())
        rec["frac_plddt_very_low"] = float((arr < 50).mean())
        rec["frac_plddt_low"] = float(((arr >= 50) & (arr < 70)).mean())
        rec["frac_plddt_confident"] = float(((arr >= 70) & (arr < 90)).mean())
        rec["frac_plddt_very_high"] = float((arr >= 90).mean())
    else:
        for k in ("plddt_mean_residue", "frac_plddt_very_low", "frac_plddt_low",
                  "frac_plddt_confident", "frac_plddt_very_high"):
            rec[k] = None

    template_pdb, template_chain = [], []
    if "_ma_template_ref_db_details" in loops:
        names, rows = loops["_ma_template_ref_db_details"]
        jc, jt = names.index("db_accession_code"), names.index("template_id")
        chains = {}
        if "_ma_template_details" in loops:
            dn, drows = loops["_ma_template_details"]
            jid, jch = dn.index("template_id"), dn.index("template_auth_asym_id")
            chains = {r[jid]: r[jch] for r in drows}
        for r in rows:
            template_pdb.append(r[jc])
            template_chain.append(f"{r[jc]}_{chains.get(r[jt], '?')}")
    rec["template_ids"] = template_pdb
    rec["template_chains"] = template_chain
    rec["n_templates"] = len(template_pdb)
    return rec


SCHEMA = pa.schema([
    ("afdb_entry_id", pa.string()),
    ("pdbx_PDB_id_code", pa.string()),
    ("model_version", pa.int16()),
    ("db_accession", pa.string()),
    ("db_code", pa.string()),
    ("gene_name", pa.string()),
    ("ncbi_taxonomy_id", pa.int64()),
    ("organism_scientific", pa.string()),
    ("seq_db_sequence_checksum", pa.string()),
    ("seq_db_isoform", pa.string()),
    ("uniprot_start", pa.int32()),
    ("uniprot_end", pa.int32()),
    ("uniprot_sequence_version_date", pa.string()),
    ("AAseq_one_letter_code", pa.string()),
    ("length", pa.int32()),
    ("plddt_global", pa.float32()),
    ("plddt_mean_residue", pa.float32()),
    ("frac_plddt_very_low", pa.float32()),
    ("frac_plddt_low", pa.float32()),
    ("frac_plddt_confident", pa.float32()),
    ("frac_plddt_very_high", pa.float32()),
    ("plddt_per_residue", pa.list_(pa.float32())),
    ("template_ids", pa.list_(pa.string())),
    ("template_chains", pa.list_(pa.string())),
    ("n_templates", pa.int16()),
    ("proteome_tar", pa.string()),
    ("parse_error", pa.string()),
])


BATCH = 20_000


def process_tar(tar_path, out_dir=None):
    tar_path = Path(tar_path)
    out = Path(out_dir or OUT_DIR) / (tar_path.name.replace(".tar", "") + ".parquet")
    if out.exists():
        return f"skip {tar_path.name}"
    t0 = time.time()
    tmp = out.with_suffix(".parquet.part")
    writer = pq.ParquetWriter(tmp, SCHEMA, compression="zstd")
    recs = []
    n_total = n_err = 0

    def flush():
        cols = {name: [r.get(name) for r in recs] for name in SCHEMA.names}
        writer.write_table(pa.table(cols, schema=SCHEMA))
        recs.clear()

    with tarfile.open(tar_path, "r|") as tar:
        for member in tar:
            if not member.name.endswith(".cif.gz"):
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            raw = f.read()
            try:
                rec = summarize(member.name, gzip.decompress(raw).decode("utf-8", "replace"))
                rec["parse_error"] = None
            except Exception as e:
                m = ENTRY_RE.search(member.name)
                rec = {"afdb_entry_id": m.group(1) if m else member.name,
                       "parse_error": f"{type(e).__name__}: {e}"}
                n_err += 1
            rec["proteome_tar"] = tar_path.name
            recs.append(rec)
            n_total += 1
            if len(recs) >= BATCH:
                flush()
                print(time.strftime("%H:%M:%S"), f"  {tar_path.name}: {n_total} entries", flush=True)
    if recs:
        flush()
    writer.close()
    tmp.rename(out)
    return f"done {tar_path.name}: {n_total} entries, {n_err} errors, {time.time() - t0:.0f}s"


def _process_job(job):
    return process_tar(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None)
    ap.add_argument("--wait", action="store_true",
                    help="keep polling for new finished tars until all expected are processed")
    ap.add_argument("--expected", type=int, default=48)
    ap.add_argument("--tar-dir", type=Path, default=TAR_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def ready():
        tars = [p for p in args.tar_dir.glob("*.tar") if (args.tar_dir / f"{p.name}.done").exists()]
        if args.only:
            tars = [p for p in tars if args.only in p.name]
        return sorted(tars, key=lambda p: -p.stat().st_size)

    seen = set()
    with Pool(args.workers) as pool:
        while True:
            todo = [p for p in ready() if p.name not in seen]
            seen.update(p.name for p in todo)
            jobs = [(str(p), str(args.out_dir)) for p in todo]
            for msg in pool.imap_unordered(_process_job, jobs):
                print(time.strftime("%H:%M:%S"), msg, flush=True)
            if not args.wait or len(seen) >= args.expected:
                break
            time.sleep(60)
    print("extraction finished", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
