#!/usr/bin/env python3
"""Fetch stored ESM Atlas mean pLDDT in batches. Never asks the server to fold.

A hash missing from the returned zip has no stored structure. That is recorded
as a null score and marked done. Network and job failures are not marked done.
The PDB is read only for the REMARK mean_plddt and ptm lines, then discarded.
"""
import io
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

POST = "https://biohub.ai/esm/protein/api/v1alpha1/proteins/batch"
JOB = "https://biohub.ai/esm/protein/api/v1alpha1/proteins/batch/jobs/"
UA = "afdb-v6-esm-plddt (academic)"


def fsync_append(path, text):
    with open(path, "a") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def load_done(path):
    done = set()
    if not path.exists():
        return done
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    done.add(json.loads(line)["sequence_hash"])
                except (json.JSONDecodeError, KeyError):
                    continue
            else:
                done.add(line.split("\t", 1)[0])
    return done


def request(url, data=None, timeout=180):
    headers = {"User-Agent": UA}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def parse_zip(raw):
    found = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for name in zf.namelist():
            if not name.endswith(".pdb"):
                continue
            seq_hash = Path(name).stem
            mean = ptm = None
            with zf.open(name) as fh:
                for _ in range(40):
                    line = fh.readline().decode("utf-8", "replace")
                    if line.startswith("REMARK mean_plddt"):
                        mean = float(line.split()[-1])
                    elif line.startswith("REMARK ptm"):
                        ptm = float(line.split()[-1])
                    if mean is not None and ptm is not None:
                        break
                    if line.startswith("ATOM"):
                        break
            found[seq_hash] = (mean, ptm)
    return found


def one_batch(hashes, poll_seconds=150):
    body = json.dumps({
        "protein_hashes": hashes,
        "topk_features": 1,
        "include_structure": True,
        "include_cluster_info": False,
        "include_sequence": False,
        "include_features": {"protein_level": False, "per_residue": False},
    }).encode()
    status, raw = request(POST, body)
    if raw[:2] == b"PK":
        return parse_zip(raw)
    rec = json.loads(raw)
    job_id = rec["job_id"]
    deadline = time.time() + poll_seconds
    download = None
    while time.time() < deadline:
        time.sleep(4)
        status, raw = request(JOB + job_id)
        if raw[:2] == b"PK":
            return parse_zip(raw)
        rec = json.loads(raw)
        if rec.get("status") in ("failed", "error"):
            raise RuntimeError("batch job " + rec.get("status"))
        if rec.get("download_url") and rec.get("status") == "completed":
            download = rec["download_url"]
            break
    if not download:
        raise RuntimeError("batch poll timed out")
    status, raw = request(download)
    if raw[:2] != b"PK":
        raise RuntimeError("batch download was not a zip")
    return parse_zip(raw)


def main():
    import pandas as pd
    out = Path("/path/to/server_data/esm_atlas_plddt")
    hashes = pd.read_csv(out / "hashes.tsv", sep="\t", dtype=str, usecols=["sequence_hash"])
    order = hashes.sequence_hash.drop_duplicates().tolist()
    jsonl = out / "scores.jsonl"
    done_path = out / "done_hashes.txt"
    fail_path = out / "fetch_failures.txt"
    done = load_done(done_path) | load_done(jsonl)
    todo = [h for h in order if h not in done]
    print(f"todo {len(todo):,}  done {len(done):,}", flush=True)
    if not todo:
        print("NOTHING_LEFT", flush=True)
        return
    streak = n_ok = n_hit = 0
    t0 = time.time()
    step = 50
    i = 0
    while i < len(todo):
        chunk = todo[i:i + step]
        try:
            found = one_batch(chunk)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                json.JSONDecodeError, RuntimeError, zipfile.BadZipFile, ValueError) as exc:
            streak += 1
            fsync_append(fail_path, f"batch\t{chunk[0]}\t{len(chunk)}\t{exc}\n")
            print(f"FAIL {len(chunk)} {exc} streak {streak}", flush=True)
            time.sleep(min(60, 5 * streak))
            if streak >= 8:
                print("STREAK_EXIT", flush=True)
                raise SystemExit(75)
            if streak >= 3 and step > 50:
                step = max(50, step // 2)
                print(f"smaller batches {step}", flush=True)
            continue
        lines = []
        for seq_hash in chunk:
            mean, ptm = found.get(seq_hash, (None, None))
            rec = {"sequence_hash": seq_hash, "mean_plddt": mean, "ptm": ptm, "folded_on_demand": False}
            lines.append(json.dumps(rec, separators=(",", ":")))
            if mean is not None:
                n_hit += 1
        fsync_append(jsonl, "\n".join(lines) + "\n")
        fsync_append(done_path, "\n".join(chunk) + "\n")
        n_ok += len(chunk)
        i += len(chunk)
        streak = 0
        step = 50
        rate = n_ok / max(time.time() - t0, 1)
        print(f"scored {i:,}/{len(todo):,}  with_plddt {n_hit:,}  {rate:.1f}/s", flush=True)
    print("fetch_pass_done", flush=True)


if __name__ == "__main__":
    main()
