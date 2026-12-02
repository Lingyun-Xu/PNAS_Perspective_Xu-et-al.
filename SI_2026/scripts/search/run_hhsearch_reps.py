#!/usr/bin/env python3
"""HHsearch the UniClust30 representative alignments against pdb70_plus3800."""
import csv
import os
import re
import subprocess
from pathlib import Path

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
SEARCH = ROOT / "campaign" / "search_reps"
DB = ROOT / "campaign" / "hhdb" / "pdb70_plus3800"
BIN = ROOT / "campaign" / "tools" / "bin" / "hhsearch"
QUERY_MSA = "uniclust30_2018_08_representative"


def result_path(acc):
    return SEARCH / "by_acc" / acc[:2] / f"{acc}.tsv"


def claim():
    pending = SEARCH / "shards" / "pending"
    running = SEARCH / "shards" / "running"
    running.mkdir(parents=True, exist_ok=True)
    for path in sorted(pending.glob("*.tsv")):
        dest = running / path.name
        try:
            path.rename(dest)
            return dest
        except OSError:
            continue
    return None


def load_labels():
    labels = {}
    with (ROOT / "campaign" / "hhdb" / "cluster_labels.tsv").open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            labels[row["hmm_name"]] = int(row["has_selected"])
    return labels


def parse_hhr(text, labels):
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


def write_row(acc, seq_id, af_id, status, fields):
    path = result_path(acc)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "db_accession", "seq_id", "af_id", "status", "query_msa",
        "top_name", "top_prob", "top_ident", "top_cov", "top_has_selected",
        "best_pdb_name", "best_pdb_prob", "best_pdb_ident", "best_pdb_cov", "best_pdb_has_selected",
        "prob_delta",
    ]
    if not fields:
        fields = ("",) * 11
    with path.open("w") as handle:
        handle.write("\t".join(header) + "\n")
        handle.write("\t".join([acc, seq_id, af_id, status, QUERY_MSA, *map(str, fields)]) + "\n")


def search_one(row, labels):
    acc = row["db_accession"]
    if result_path(acc).exists():
        return
    a3m = SEARCH / "a3m" / f"{acc}.a3m"
    hhr = SEARCH / "tmp" / f"{os.getpid()}_{acc}.hhr"
    hhr.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not a3m.exists():
            raise FileNotFoundError(a3m)
        subprocess.run(
            [str(BIN), "-i", str(a3m), "-d", str(DB), "-o", str(hhr),
             "-cpu", os.environ.get("NSLOTS", "2"), "-maxmem", "6",
             "-v", "0", "-z", "20", "-b", "20"],
            check=True,
        )
        fields = parse_hhr(hhr.read_text(errors="replace"), labels)
        write_row(acc, row["seq_id"], row["af_id"], "ok", fields)
    except Exception as exc:
        write_row(acc, row["seq_id"], row["af_id"], f"error:{type(exc).__name__}", None)
        print(f"error {acc} {exc}", flush=True)
    finally:
        if hhr.exists():
            hhr.unlink()


def finish_shard(path):
    dest = SEARCH / "shards" / "done" / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        path.unlink()
    else:
        path.rename(dest)


def maybe_done():
    pending = SEARCH / "shards" / "pending"
    running = SEARCH / "shards" / "running"
    if any(pending.glob("*.tsv")) or any(running.glob("*.tsv")):
        return
    marker = SEARCH / "SEARCH_REP_DONE"
    try:
        fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return
    os.write(fd, b"uniclust30_2018_08_representative\n")
    os.close(fd)
    print("SEARCH_REP_DONE", flush=True)


def main():
    labels = load_labels()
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
        finish_shard(shard)
        print(f"shard {shard.name} proteins {done}", flush=True)
    maybe_done()


if __name__ == "__main__":
    main()
