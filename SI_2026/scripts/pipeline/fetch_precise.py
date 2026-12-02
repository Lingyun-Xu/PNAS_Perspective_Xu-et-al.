#!/usr/bin/env python3
"""Fetch the full ESM Atlas mean pLDDT for proteins already known to be in the Atlas.

Reads scores.jsonl and keeps the last record per hash. A hash is fetched only when
that record has a mean and no source. Those are the batch rows, whose number came
from a two-decimal PDB header. The single-protein JSON GET is used. Structures are
not requested. fold_on_miss stays false. Results go to scores_precise.jsonl.
scores.jsonl and done_hashes.txt are not modified.
"""
import argparse
import http.client
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://biohub.ai/esm/protein/api/v1alpha1/proteins/"


def fsync_append(path, text):
    with open(path, "a") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def fetch_one(seq_hash, timeout=60):
    url = BASE + seq_hash + "?fold_on_miss=false&topk_features=1"
    req = urllib.request.Request(url, headers={"User-Agent": "afdb-v6-esm-plddt (academic)"})
    last = "request failed"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                body = json.loads(raw.decode("utf-8"))
            if body.get("folded_on_demand"):
                raise RuntimeError("server folded on demand; refusing the score")
            return {
                "sequence_hash": seq_hash,
                "mean_plddt": body.get("mean_plddt"),
                "ptm": body.get("ptm"),
                "source": body.get("source"),
                "folded_on_demand": False,
                "nbytes": len(raw),
            }
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code == 404:
                return {
                    "sequence_hash": seq_hash,
                    "mean_plddt": None,
                    "ptm": None,
                    "source": None,
                    "folded_on_demand": False,
                    "http": 404,
                }
            if exc.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(last) from exc
            time.sleep(min(20, 2 ** attempt))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError,
                http.client.IncompleteRead, http.client.HTTPException, OSError) as exc:
            last = str(exc)[:200]
            time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(last)


def hashes_to_fetch(jsonl, precise):
    state = {}
    with jsonl.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            seq_hash = rec.get("sequence_hash")
            if not seq_hash:
                continue
            if rec.get("mean_plddt") is None:
                state[seq_hash] = 0
            elif rec.get("source"):
                state[seq_hash] = 2
            else:
                state[seq_hash] = 1
    done = set()
    if precise.exists():
        with precise.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["sequence_hash"])
                except (json.JSONDecodeError, KeyError):
                    continue
    todo = [h for h, flag in state.items() if flag == 1 and h not in done]
    n_already = sum(1 for flag in state.values() if flag == 2)
    return todo, n_already, len(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/path/to/server_data/esm_atlas_plddt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--streak-limit", type=int, default=40)
    args = ap.parse_args()
    out = Path(args.outdir)
    jsonl = out / "scores.jsonl"
    precise = out / "scores_precise.jsonl"
    fail_path = out / "precise_failures.txt"
    todo, n_already, n_done = hashes_to_fetch(jsonl, precise)
    print(
        f"need {len(todo):,}  already_json {n_already:,}  precise_file {n_done:,}  workers {args.workers}",
        flush=True,
    )
    if args.limit > 0:
        todo = todo[: args.limit]
        print(f"limit {len(todo):,}", flush=True)
    if not todo:
        print("NOTHING_LEFT", flush=True)
        return
    lock = threading.Lock()
    stop = threading.Event()
    stats = {"ok": 0, "hit": 0, "streak": 0}
    t0 = time.time()

    def work(seq_hash):
        if stop.is_set():
            return
        try:
            rec = fetch_one(seq_hash)
        except RuntimeError as exc:
            with lock:
                stats["streak"] += 1
                streak = stats["streak"]
                fsync_append(fail_path, f"{seq_hash}\t{exc}\n")
                print(f"FAIL {seq_hash} {exc} streak {streak}", flush=True)
                if streak >= args.streak_limit:
                    stop.set()
            return
        rec.pop("nbytes", None)
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        with lock:
            fsync_append(precise, line)
            stats["streak"] = 0
            stats["ok"] += 1
            if rec.get("mean_plddt") is not None:
                stats["hit"] += 1
            n = stats["ok"]
            if n % 50 == 0 or n == len(todo):
                rate = n / max(time.time() - t0, 1)
                left = (len(todo) - n) / max(rate, 0.01)
                print(
                    f"precise {n:,}/{len(todo):,}  with_plddt {stats['hit']:,}  {rate:.2f}/s  left_h {left / 3600:.1f}",
                    flush=True,
                )

    pending = queue.Queue()
    for seq_hash in todo:
        pending.put(seq_hash)

    def worker():
        while not stop.is_set():
            try:
                seq_hash = pending.get_nowait()
            except queue.Empty:
                return
            try:
                work(seq_hash)
            except Exception as exc:
                with lock:
                    stats["streak"] += 1
                    streak = stats["streak"]
                    fsync_append(fail_path, f"{seq_hash}\t{exc}\n")
                    print(f"FAIL {seq_hash} {exc} streak {streak}", flush=True)
                    if streak >= args.streak_limit:
                        stop.set()
            finally:
                pending.task_done()

    threads = []
    for _ in range(max(1, args.workers)):
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    if stop.is_set() or not pending.empty():
        print(
            f"STREAK_EXIT left {pending.qsize()} {time.strftime('%Y-%m-%d %H:%M:%S')}",
            flush=True,
        )
        raise SystemExit(75)
    print("precise_pass_done", flush=True)


if __name__ == "__main__":
    main()
