#!/usr/bin/env python3
"""HHsearch the 25,688 plant UniClust30 representative alignments against hhdb_<variant>.

Same query alignments, options (-z 20 -b 20 -maxmem 6) and output format as run_hhsearch_reps.py.
Workers claim shards from search_reps_<variant>/shards/pending.
"""
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import BIN, CAMP, check_variant  # noqa: E402
import run_hhsearch_reps as base  # noqa: E402  (parse_hhr, QUERY_MSA)

VARIANT = check_variant(sys.argv[1])
SEARCH = CAMP / f"search_reps_{VARIANT}"
DB = CAMP / f"hhdb_{VARIANT}" / f"pdb70_{VARIANT}"
A3M = CAMP / "search_reps" / "a3m"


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
    with path.open("w") as handle:
        handle.write("\t".join(header) + "\n")
        handle.write("\t".join([acc, seq_id, af_id, status, base.QUERY_MSA, *map(str, fields)]) + "\n")


def search_one(row, labels):
    acc = row["db_accession"]
    if result_path(acc).exists():
        return
    a3m = A3M / f"{acc}.a3m"
    hhr = SEARCH / "tmp" / f"{os.getpid()}_{acc}.hhr"
    hhr.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not a3m.exists():
            raise FileNotFoundError(a3m)
        import subprocess
        subprocess.run([str(BIN / "hhsearch"), "-i", str(a3m), "-d", str(DB), "-o", str(hhr),
                        "-cpu", os.environ.get("NSLOTS", "2"), "-maxmem", "6", "-v", "0", "-z", "20", "-b", "20"],
                       check=True)
        write_row(acc, row["seq_id"], row["af_id"], "ok", base.parse_hhr(hhr.read_text(errors="replace"), labels))
    except Exception as exc:
        write_row(acc, row["seq_id"], row["af_id"], f"error:{type(exc).__name__}", None)
        print(f"error {acc} {exc}", flush=True)
    finally:
        if hhr.exists():
            hhr.unlink()


def main():
    labels = {}
    with (CAMP / f"hhdb_{VARIANT}" / "cluster_labels.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            labels[row["hmm_name"]] = 0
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
            os.close(fd)
            print("SEARCH_REP_DONE", flush=True)
        except FileExistsError:
            pass


if __name__ == "__main__":
    main()
