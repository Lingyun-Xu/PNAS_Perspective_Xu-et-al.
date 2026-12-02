#!/usr/bin/env python3
"""HH-suite database of the baseline template pool plus sel3800.

Baseline template pool: the September 2026 PDB protein sequences without the 3,825 plant sequences first released
after 3 February 2021 (pdb3825). Selected proteins: the 3,800 of counterfactual/cf_sel3800_selected.tsv, each as the
sequence of its representative accession (the accession with the lowest pLDDT among those sharing the sequence),
named sel_AF-<accession>-F1. Clustering, MSAs and HMMs exactly as build_hhdb_variant.py (MMseqs2 70% identity, 80% coverage; one HMM per cluster). A cluster is marked
selected when any member is a selected protein.
"""
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
CAMP = ROOT / "campaign"
DB = CAMP / "hhdb_set2"
PREFIX = DB / "pdb70_set2"
BIN = CAMP / "tools" / "bin"
SEL = CAMP / "counterfactual" / "cf_sel3800_selected.tsv"
PDB3825 = ROOT / "distances" / "plant_library" / "excluded_embed_ids.txt"
AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean(seq):
    return "".join(ch if ch in AA else "X" for ch in str(seq).upper() if ch.isalpha() or ch in AA)


def run(cmd):
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def write_fasta():
    recent = set(PDB3825.read_text().split())
    if len(recent) != 3825:
        raise SystemExit(f"expected 3825 recent plant sequences, found {len(recent)}")
    sel = pd.read_csv(SEL, sep="\t", dtype={"seq_id": str, "representative_accession": str})
    if sel.seq_id.nunique() != 3800:
        raise SystemExit(f"expected 3800 selected sequences, found {sel.seq_id.nunique()}")
    q = pd.read_parquet(ROOT / "af_queries.parquet", columns=["db_accession", "seq_id", "sequence"])
    q["db_accession"] = q.db_accession.astype(str)
    seq_of = dict(zip(q.db_accession, q.sequence.astype(str)))
    chains = pd.read_parquet(ROOT / "pdb_fasta/pdb_chain_map.parquet", columns=["embed_id", "sequence_clean"])
    chains = chains.drop_duplicates("embed_id")
    fasta = DB / "combined.fasta"
    n_pdb = n_sel = skipped = dropped = 0
    with fasta.open("w") as handle:
        for eid, seq in zip(chains.embed_id.astype(str), chains.sequence_clean.astype(str)):
            text = clean(seq)
            if len(text) < 10 or eid in ("", "nan"):
                skipped += 1
                continue
            if eid in recent:
                dropped += 1
                continue
            handle.write(f">pdb_{eid}\n{text}\n")
            n_pdb += 1
        for acc in sel.representative_accession:
            text = clean(seq_of.get(acc, ""))
            if len(text) < 10:
                skipped += 1
                continue
            handle.write(f">sel_AF-{acc}-F1\n{text}\n")
            n_sel += 1
    print(f"fasta pdb {n_pdb:,} excluded_pdb3825 {dropped:,} selected {n_sel:,} skipped {skipped:,}", flush=True)
    if n_sel < 3790 or dropped < 3000:
        raise SystemExit("unexpected FASTA composition")
    return fasta


def write_labels(clu_tsv):
    members = {}
    with open(clu_tsv) as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                members.setdefault(parts[0].split()[0], []).append(parts[1].split()[0])
    n_with = 0
    with (DB / "cluster_labels.tsv").open("w") as handle:
        handle.write("hmm_name\thas_selected\tn_members\tn_selected\n")
        for rep, mems in members.items():
            n_sel = sum(m.startswith("sel_") for m in mems)
            n_with += int(n_sel > 0)
            handle.write(f"{rep}\t{int(n_sel > 0)}\t{len(mems)}\t{n_sel}\n")
    print(f"clusters {len(members):,} with_selected {n_with:,}", flush=True)
    if n_with == 0:
        raise SystemExit("no cluster contains a selected sequence")


def result2msa_mode(mmseqs):
    import re
    proc = subprocess.run([mmseqs, "result2msa", "-h"], capture_output=True, text=True)
    text = (proc.stdout or "") + (proc.stderr or "")
    (DB / "result2msa_help.txt").write_text(text)
    a3m = re.search(r"(?m)^\s*(\d+):\s+A3M format\b", text)
    fasta = re.search(r"(?m)^\s*(\d+):\s+aligned FASTA DB\b", text)
    if a3m:
        return a3m.group(1), "a3m"
    if fasta:
        return fasta.group(1), "fasta"
    raise SystemExit("could not find an A3M or FASTA result2msa mode")


def read_fasta(path):
    name, chunks, records = None, [], []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(chunks)))
                name, chunks = line[1:].split()[0], []
            else:
                chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def fasta_to_a3m(records):
    query_name, query = records[0]
    lines = [f">{query_name}", query.replace("-", "").replace(".", "")]
    for name, seq in records[1:]:
        if len(seq) != len(query):
            continue
        chars = []
        for q, s in zip(query, seq):
            if q not in "-.":
                chars.append("-" if s in "-." else s.upper())
            elif s not in "-.":
                chars.append(s.lower())
        lines.append(f">{name}")
        lines.append("".join(chars))
    return "\n".join(lines) + "\n"


def hmm_from_msa(path, hhm_dir, mode):
    if mode == "a3m":
        first = path.open().readline().strip()
        name = first[1:].split()[0] if first.startswith(">") else path.stem
        a3m, remove = path, False
    else:
        records = read_fasta(path)
        if not records:
            return False
        records = records[:500]
        name = records[0][0].split()[0]
        a3m = hhm_dir / (path.stem + ".a3m")
        a3m.write_text(fasta_to_a3m(records))
        remove = True
    hhm = hhm_dir / f"{name.replace('/', '_')}.hhm"
    proc = subprocess.run([str(BIN / "hhmake"), "-i", str(a3m), "-o", str(hhm), "-v", "0", "-name", name],
                          capture_output=True, text=True)
    if remove and a3m.exists():
        a3m.unlink()
    if proc.returncode != 0 or not hhm.exists():
        with (DB / "hhmake_errors.txt").open("a") as handle:
            handle.write(f"{path}\n{proc.stderr}\n")
        return False
    return True


def build_hmms(msa_dir, mode):
    hhm_dir = DB / "hhm"
    if hhm_dir.exists():
        shutil.rmtree(hhm_dir)
    hhm_dir.mkdir(parents=True)
    files = sorted(p for p in msa_dir.iterdir() if p.is_file())
    print(f"msa files {len(files):,} mode {mode}", flush=True)
    made = seen = 0
    for start in range(0, len(files), 400):
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(hmm_from_msa, p, hhm_dir, mode) for p in files[start:start + 400]]
            for future in as_completed(futures):
                made += int(bool(future.result()))
                seen += 1
        if seen % 4000 == 0 or start + 400 >= len(files):
            print(f"hhmake {made:,}/{seen:,}", flush=True)
    if made < 0.95 * len(files):
        raise SystemExit(f"hhmake made only {made} of {len(files)} HMMs")
    run([str(BIN / "ffindex_build"), "-s", f"{PREFIX}_hhm.ffdata", f"{PREFIX}_hhm.ffindex", str(hhm_dir)])
    (DB / "DB_DONE").write_text(f"hmms {made}\n")
    print("DB_DONE", flush=True)


def main():
    if (DB / "DB_DONE").exists() and Path(f"{PREFIX}_hhm.ffindex").exists():
        print("database already built", flush=True)
        return
    DB.mkdir(parents=True, exist_ok=True)
    mmseqs = str(BIN / "mmseqs")
    fasta = write_fasta()
    seqdb, clu, tmp = DB / "seqDB", DB / "clu", DB / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    if not (DB / "clu.tsv").exists():
        run([mmseqs, "createdb", str(fasta), str(seqdb)])
        run([mmseqs, "cluster", str(seqdb), str(clu), str(tmp), "--threads", "8", "--min-seq-id", "0.7",
             "-c", "0.8", "--cov-mode", "0", "--cluster-mode", "0", "-v", "2"])
        run([mmseqs, "createtsv", str(seqdb), str(seqdb), str(clu), str(DB / "clu.tsv")])
    write_labels(DB / "clu.tsv")
    mode_num, mode = result2msa_mode(mmseqs)
    msa_db, msa_dir = DB / "msaDB", DB / "msa_unpacked"
    for path in DB.glob("msaDB*"):
        path.unlink()
    run([mmseqs, "result2msa", str(seqdb), str(seqdb), str(clu), str(msa_db),
         "--msa-format-mode", mode_num, "--threads", "8"])
    if msa_dir.exists():
        shutil.rmtree(msa_dir)
    msa_dir.mkdir(parents=True)
    run([mmseqs, "unpackdb", str(msa_db), str(msa_dir), "--unpack-name-mode", "0", "--unpack-suffix", ".msa"])
    build_hmms(msa_dir, mode)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(msa_dir, ignore_errors=True)
    shutil.rmtree(DB / "hhm", ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
