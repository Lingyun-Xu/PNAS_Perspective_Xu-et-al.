#!/usr/bin/env python3
"""Build an HH-suite database from September 2026 PDB sequences only (no selected proteins).

Variant pdbonly   : all PDB protein sequences (as in hhdb/, without the 3,800 selected).
Variant minus3825 : the same without the 3,825 plant sequences first released after 2021-02-03.
Clustering, MSAs and HMMs follow build_template_db.py exactly (MMseqs2 70% identity, 80% coverage).
cluster_labels.tsv also records how many members of each cluster are pdb3825 sequences.
"""
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import BIN, CAMP, ROOT, check_variant, pdb3825_ids  # noqa: E402

AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean(seq):
    return "".join(ch if ch in AA else "X" for ch in str(seq).upper() if ch.isalpha() or ch in AA)


def run(cmd):
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def write_fasta(db, exclude):
    chains = pd.read_parquet(ROOT / "pdb_fasta/pdb_chain_map.parquet", columns=["embed_id", "sequence_clean"])
    chains = chains.drop_duplicates("embed_id")
    fasta = db / "combined.fasta"
    n = skipped = dropped = 0
    with fasta.open("w") as handle:
        for eid, seq in zip(chains.embed_id.astype(str), chains.sequence_clean.astype(str)):
            text = clean(seq)
            if len(text) < 10 or eid in ("", "nan"):
                skipped += 1
                continue
            if eid in exclude:
                dropped += 1
                continue
            handle.write(f">pdb_{eid}\n{text}\n")
            n += 1
    print(f"fasta pdb {n:,} excluded_pdb3825 {dropped:,} skipped {skipped:,}", flush=True)
    return fasta


def write_labels(db, clu_tsv, recent):
    members = {}
    with open(clu_tsv) as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                members.setdefault(parts[0].split()[0], []).append(parts[1].split()[0])
    with (db / "cluster_labels.tsv").open("w") as handle:
        handle.write("hmm_name\thas_selected\tn_members\tn_pdb3825\n")
        for rep, mems in members.items():
            n_recent = sum(m[len("pdb_"):] in recent for m in mems)
            handle.write(f"{rep}\t0\t{len(mems)}\t{n_recent}\n")
    print(f"clusters {len(members):,}", flush=True)


def result2msa_mode(db, mmseqs):
    import re
    proc = subprocess.run([mmseqs, "result2msa", "-h"], capture_output=True, text=True)
    text = (proc.stdout or "") + (proc.stderr or "")
    a3m = re.search(r"(?m)^\s*(\d+):\s+A3M format\b", text)
    fasta = re.search(r"(?m)^\s*(\d+):\s+aligned FASTA DB\b", text)
    if a3m:
        return a3m.group(1), "a3m"
    if fasta:
        return fasta.group(1), "fasta"
    raise SystemExit("could not find an A3M or FASTA result2msa mode")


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


def hmm_from_msa(db, path, hhm_dir, mode):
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
        with (db / "hhmake_errors.txt").open("a") as handle:
            handle.write(f"{path}\n{proc.stderr}\n")
        return False
    return True


def build_hmms(db, prefix, msa_dir, mode):
    hhm_dir = db / "hhm"
    if hhm_dir.exists():
        shutil.rmtree(hhm_dir)
    hhm_dir.mkdir(parents=True)
    files = sorted(p for p in msa_dir.iterdir() if p.is_file())
    print(f"msa files {len(files):,} mode {mode}", flush=True)
    made = seen = 0
    for start in range(0, len(files), 400):
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(hmm_from_msa, db, p, hhm_dir, mode) for p in files[start:start + 400]]
            for future in as_completed(futures):
                made += int(bool(future.result()))
                seen += 1
        if seen % 4000 == 0 or start + 400 >= len(files):
            print(f"hhmake {made:,}/{seen:,}", flush=True)
    if made < 0.95 * len(files):
        raise SystemExit(f"hhmake made only {made} of {len(files)} HMMs")
    run([str(BIN / "ffindex_build"), "-s", f"{prefix}_hhm.ffdata", f"{prefix}_hhm.ffindex", str(hhm_dir)])
    (db / "DB_DONE").write_text(f"hmms {made}\n")
    print("DB_DONE", flush=True)


def main():
    variant = check_variant(sys.argv[1])
    db = CAMP / f"hhdb_{variant}"
    prefix = db / f"pdb70_{variant}"
    if (db / "DB_DONE").exists() and (db / f"pdb70_{variant}_hhm.ffindex").exists():
        print("database already built", flush=True)
        return
    db.mkdir(parents=True, exist_ok=True)
    recent = pdb3825_ids()
    mmseqs = str(BIN / "mmseqs")
    fasta = write_fasta(db, recent if variant == "minus3825" else set())
    seqdb, clu, tmp = db / "seqDB", db / "clu", db / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    if not (db / "clu.tsv").exists():
        run([mmseqs, "createdb", str(fasta), str(seqdb)])
        run([mmseqs, "cluster", str(seqdb), str(clu), str(tmp), "--threads", "8", "--min-seq-id", "0.7",
             "-c", "0.8", "--cov-mode", "0", "--cluster-mode", "0", "-v", "2"])
        run([mmseqs, "createtsv", str(seqdb), str(seqdb), str(clu), str(db / "clu.tsv")])
    write_labels(db, db / "clu.tsv", recent)
    mode_num, mode = result2msa_mode(db, mmseqs)
    msa_db, msa_dir = db / "msaDB", db / "msa_unpacked"
    for path in db.glob("msaDB*"):
        path.unlink()
    run([mmseqs, "result2msa", str(seqdb), str(seqdb), str(clu), str(msa_db),
         "--msa-format-mode", mode_num, "--threads", "8"])
    if msa_dir.exists():
        shutil.rmtree(msa_dir)
    msa_dir.mkdir(parents=True)
    run([mmseqs, "unpackdb", str(msa_db), str(msa_dir), "--unpack-name-mode", "0", "--unpack-suffix", ".msa"])
    build_hmms(db, prefix, msa_dir, mode)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(msa_dir, ignore_errors=True)
    shutil.rmtree(db / "hhm", ignore_errors=True)


if __name__ == "__main__":
    main()
