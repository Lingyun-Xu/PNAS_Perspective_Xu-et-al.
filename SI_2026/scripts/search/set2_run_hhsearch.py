#!/usr/bin/env python3
"""HHsearch the 25,688 plant UniClust30 representative alignments against hhdb_set2/pdb70_set2.

Same query alignments (campaign/search_reps/a3m), options (-z 20 -b 20 -maxmem 6), hit parsing and output format as
run_hhsearch_variant.py. Workers claim shards from search_reps_set2/shards/pending. If the disk is full,
a worker waits for space instead of writing an error row.
"""
import csv
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
CAMP = ROOT / "campaign"
SEARCH = CAMP / "search_reps_set2"
DB = CAMP / "hhdb_set2" / "pdb70_set2"
LABELS = CAMP / "hhdb_set2" / "cluster_labels.tsv"
A3M = CAMP / "search_reps" / "a3m"
HHSEARCH = CAMP / "tools" / "bin" / "hhsearch"
QUERY_MSA = "uniclust30_2018_08_representative"
MIN_FREE_GB = 2


def disk_ok():
    st = os.statvfs(str(SEARCH))
    return st.f_bavail * st.f_frsize >= MIN_FREE_GB * 2 ** 30


def wait_for_space(max_hours=24):
    waited = 0
    while not disk_ok():
        if waited == 0:
            print(f"{time.ctime()} less than {MIN_FREE_GB} GB free; waiting", flush=True)
        if waited >= max_hours * 3600:
            raise SystemExit("disk still full; stopping without writing rows")
        time.sleep(300)
        waited += 300
    if waited:
        print(f"{time.ctime()} space back after {waited // 60} min", flush=True)


def parse_hhr(text, labels):
    """Top hit and best hit without a selected protein, from the hit list and the alignment blocks."""
    hits = []
    for line in text.splitlines():
        match = re.match(r"\s+(\d+)\s+(\S+)\s+([0-9]*\.?[0-9]+)\b", line)
        if not match:
            continue
        rank = int(match.group(1))
        if rank != len(hits) + 1:
            continue
        hits.append({"name": match.group(2), "prob": float(match.group(3)), "ident": "", "cols": ""})
        if len(hits) >= 20:
            break
    for part in re.split(r"\n>", text)[1:]:
        name = part.split()[0]
        ident = re.search(r"Identities=([0-9.]+)%", part)
        cols = re.search(r"Aligned_cols=(\d+)", part)
        for hit in hits:
            if hit["name"] == name and hit["ident"] == "":
                hit["ident"] = ident.group(1) if ident else ""
                hit["cols"] = cols.group(1) if cols else ""
                break
    match_cols = re.search(r"^Match_columns\s+(\d+)", text, re.M)
    qlen = float(match_cols.group(1)) if match_cols else 0.0

    def pack(hit):
        cov = ""
        if qlen and hit["cols"]:
            cov = f"{float(hit['cols']) / qlen:.4f}"
        selected = int(labels.get(hit["name"], 0))
        if hit["name"].startswith("sel_"):
            selected = 1
        return hit["name"], f"{hit['prob']:.2f}", hit["ident"], cov, selected

    if not hits:
        return ("", "", "", "", 0, "", "", "", "", 0, "")
    top = pack(hits[0])
    ordinary = None
    for hit in hits:
        packed = pack(hit)
        if packed[4] == 0:
            ordinary = packed
            break
    if ordinary is None:
        ordinary = ("", "", "", "", 0)
    delta = f"{float(top[1]) - float(ordinary[1]):.2f}" if ordinary[1] else ""
    return top + ordinary + (delta,)


def result_path(acc):
    return SEARCH / "by_acc" / acc[:2] / f"{acc}.tsv"


def claim():
    pending, running = SEARCH / "shards" / "pending", SEARCH / "shards" / "running"
    running.mkdir(parents=True, exist_ok=True)
    for path in sorted(pending.glob("*.tsv")):
        try:
            dest = running / path.name
            path.rename(dest)
            return dest
        except OSError:
            continue
    return None


def write_row(acc, seq_id, af_id, status, fields):
    path = result_path(acc)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["db_accession", "seq_id", "af_id", "status", "query_msa",
              "top_name", "top_prob", "top_ident", "top_cov", "top_has_selected",
              "best_pdb_name", "best_pdb_prob", "best_pdb_ident", "best_pdb_cov", "best_pdb_has_selected",
              "prob_delta"]
    fields = fields or ("",) * 11
    tmp = path.with_suffix(".part")
    with tmp.open("w") as handle:
        handle.write("\t".join(header) + "\n")
        handle.write("\t".join([acc, seq_id, af_id, status, QUERY_MSA, *map(str, fields)]) + "\n")
    tmp.rename(path)


def run_one(acc, labels):
    a3m = A3M / f"{acc}.a3m"
    hhr = SEARCH / "tmp" / f"{os.getpid()}_{acc}.hhr"
    hhr.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not a3m.exists():
            raise FileNotFoundError(a3m)
        subprocess.run([str(HHSEARCH), "-i", str(a3m), "-d", str(DB), "-o", str(hhr),
                        "-cpu", os.environ.get("NSLOTS", "2"), "-maxmem", "6", "-v", "0", "-z", "20", "-b", "20"],
                       check=True)
        return "ok", parse_hhr(hhr.read_text(errors="replace"), labels), None
    except Exception as exc:
        return f"error:{type(exc).__name__}", None, exc
    finally:
        if hhr.exists():
            hhr.unlink()


def search_one(row, labels):
    acc = row["db_accession"]
    if result_path(acc).exists():
        return
    for _ in range(4):
        wait_for_space()
        status, fields, exc = run_one(acc, labels)
        if status == "ok" or disk_ok():
            break
        print(f"disk full during {acc}; retrying when space returns", flush=True)
    if status != "ok":
        print(f"error {acc} {exc}", flush=True)
    wait_for_space()
    write_row(acc, row["seq_id"], row["af_id"], status, fields)


def main():
    labels = {}
    with LABELS.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            labels[row["hmm_name"]] = int(row["has_selected"])
    done = 0
    while True:
        shard = claim()
        if shard is None:
            break
        with shard.open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        for row in rows:
            search_one(row, labels)
            done += 1
        dest = SEARCH / "shards" / "done" / shard.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shard.rename(dest)
        print(f"shard {shard.name} proteins {done}", flush=True)
    pending, running = SEARCH / "shards" / "pending", SEARCH / "shards" / "running"
    if not any(pending.glob("*.tsv")) and not any(running.glob("*.tsv")):
        try:
            fd = os.open(str(SEARCH / "SEARCH_REP_DONE"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, b"uniclust30_2018_08_representative vs pdb70_set2\n")
            os.close(fd)
            print("SEARCH_REP_DONE", flush=True)
        except FileExistsError:
            pass


if __name__ == "__main__":
    main()
