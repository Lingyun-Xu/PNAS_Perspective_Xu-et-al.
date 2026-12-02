#!/usr/bin/env python3
"""RCSB GraphQL fetch, one polymer chain per row. Safe to kill and restart.

Progress is an append-only JSONL. Each PDB id is marked done only after its
lines are flushed and fsynced. A crash loses at most the entry in flight.
A failed batch is split until the bad id is isolated. That id is retried,
with the attempt count on disk, and is never marked done. After a streak of
network errors the process exits so a wrapper can start a fresh session.
"""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import requests

ENTRY_QUERY = """
query($ids:[String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info { initial_release_date }
    polymer_entities {
      rcsb_id
      entity_poly {
        pdbx_seq_one_letter_code
        pdbx_seq_one_letter_code_can
        rcsb_entity_polymer_type
      }
      rcsb_entity_source_organism { scientific_name }
      rcsb_polymer_entity_container_identifiers { asym_ids auth_asym_ids }
    }
  }
}
"""

FEATURE_QUERY = """
query($ids:[String!]!) {
  polymer_entity_instances(instance_ids: $ids) {
    rcsb_id
    rcsb_polymer_instance_feature {
      type
      feature_positions { beg_seq_id end_seq_id }
    }
  }
}
"""

ENTRY_ONE = """
query($id:String!) {
  entry(entry_id: $id) {
    rcsb_id
    rcsb_accession_info { initial_release_date }
    polymer_entities {
      rcsb_id
      entity_poly {
        pdbx_seq_one_letter_code
        pdbx_seq_one_letter_code_can
        rcsb_entity_polymer_type
      }
      rcsb_entity_source_organism { scientific_name }
      rcsb_polymer_entity_container_identifiers { asym_ids auth_asym_ids }
    }
  }
}
"""

URL = "https://data.rcsb.org/graphql"
USE_BATCH = True
INVALID_ORG = {"", "?", "unknown", "Unknown", "UNKNOWN"}
EMPTY = {
    "initial_release_date": None, "entity_id": None, "sequence": "", "sequence_can": "",
    "polymer_type": None, "source_organism": None, "asym_id": None, "auth_asym_id": None,
    "instance_id": None, "unobserved_json": "[]",
}


def fsync_append(path, text):
    with open(path, "a") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def load_ids(path):
    if not path.exists():
        return set()
    out = set()
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    pdb = json.loads(line).get("pdb_id")
                except json.JSONDecodeError:
                    continue
                if pdb:
                    out.add(str(pdb).upper())
            else:
                out.add(line.split("\t", 1)[0].upper())
    return out


def post(session, query, variables, timeout=90, retries=4):
    payload = {"query": query, "variables": variables}
    last = "graphql failed"
    for attempt in range(retries):
        try:
            response = session.post(URL, json=payload, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {response.status_code}"
                time.sleep(min(20, 2 ** attempt))
                continue
            response.raise_for_status()
            body = response.json()
            data = body.get("data") or {}
            if body.get("errors"):
                last = json.dumps(body["errors"])[:400]
                # A wrong field name will not start working on the next try.
                if "Cannot query field" in last:
                    raise RuntimeError(last)
                time.sleep(min(20, 2 ** attempt))
                continue
            if not data or any(value is None for value in data.values()):
                last = "empty graphql data"
                time.sleep(min(20, 2 ** attempt))
                continue
            return data
        except RuntimeError:
            raise
        except (requests.RequestException, ValueError) as exc:
            last = str(exc)[:400]
            time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(last)


def source_name(entity):
    for org in entity.get("rcsb_entity_source_organism") or []:
        name = (org or {}).get("scientific_name")
        if name and str(name).strip() not in INVALID_ORG:
            return str(name).strip()
    return None


def rows_for_entry(entry):
    pdb = (entry.get("rcsb_id") or "").upper()
    released = (entry.get("rcsb_accession_info") or {}).get("initial_release_date")
    out = []
    for entity in entry.get("polymer_entities") or []:
        poly = entity.get("entity_poly") or {}
        polymer = poly.get("rcsb_entity_polymer_type")
        if not polymer:
            continue
        ids = entity.get("rcsb_polymer_entity_container_identifiers") or {}
        asyms = list(ids.get("asym_ids") or [])
        auths = list(ids.get("auth_asym_ids") or [])
        if len(auths) < len(asyms):
            auths = auths + [None] * (len(asyms) - len(auths))
        if not asyms and auths:
            asyms = list(auths)
        organism = source_name(entity)
        for asym, auth in zip(asyms, auths):
            if not asym:
                continue
            out.append({
                "pdb_id": pdb,
                "initial_release_date": released,
                "entity_id": entity.get("rcsb_id"),
                "sequence": poly.get("pdbx_seq_one_letter_code") or "",
                "sequence_can": poly.get("pdbx_seq_one_letter_code_can") or "",
                "polymer_type": polymer,
                "source_organism": organism,
                "asym_id": asym,
                "auth_asym_id": auth if auth else asym,
                "instance_id": f"{pdb}.{asym}",
                "unobserved_json": "[]",
            })
    return out


def attach_unobserved(session, rows, sleep):
    if not rows:
        return
    ids = [r["instance_id"] for r in rows]
    found = {}
    for start in range(0, len(ids), 100):
        data = post(session, FEATURE_QUERY, {"ids": ids[start:start + 100]})
        for inst in data.get("polymer_entity_instances") or []:
            if not inst or not inst.get("rcsb_id"):
                continue
            spans = []
            for feat in inst.get("rcsb_polymer_instance_feature") or []:
                if not feat or feat.get("type") != "UNOBSERVED_RESIDUE_XYZ":
                    continue
                for pos in feat.get("feature_positions") or []:
                    if isinstance(pos, dict) and pos.get("beg_seq_id") is not None:
                        spans.append({"beg_seq_id": int(pos["beg_seq_id"]),
                                      "end_seq_id": int(pos.get("end_seq_id") or pos["beg_seq_id"])})
            found[inst["rcsb_id"]] = spans
        time.sleep(sleep)
    for row in rows:
        row["unobserved_json"] = json.dumps(found.get(row["instance_id"], []), separators=(",", ":"))


def fetch_entries(session, pdb_ids, sleep):
    """Return (rows_by_pdb, errors_by_pdb). A bad id is split out of the batch."""
    global USE_BATCH
    if not USE_BATCH:
        out, errors = {}, {}
        for pdb in pdb_ids:
            try:
                data = post(session, ENTRY_ONE, {"id": pdb})
            except RuntimeError as exc:
                errors[pdb] = str(exc)
                continue
            entry = data.get("entry")
            if not entry:
                out[pdb] = [dict(EMPTY, pdb_id=pdb)]
                continue
            rows = rows_for_entry(entry)
            if not rows:
                released = (entry.get("rcsb_accession_info") or {}).get("initial_release_date")
                out[pdb] = [dict(EMPTY, pdb_id=pdb, initial_release_date=released)]
                continue
            try:
                attach_unobserved(session, rows, sleep)
                out[pdb] = rows
            except RuntimeError as exc:
                errors[pdb] = str(exc)
        return out, errors
    try:
        data = post(session, ENTRY_QUERY, {"ids": pdb_ids})
    except RuntimeError as exc:
        if "Cannot query field" in str(exc) and "entries" in str(exc):
            USE_BATCH = False
            print("entries() is not in this schema; using entry() one id at a time", flush=True)
            return fetch_entries(session, pdb_ids, sleep)
        if len(pdb_ids) == 1:
            return {}, {pdb_ids[0]: str(exc)}
        mid = len(pdb_ids) // 2
        left_rows, left_err = fetch_entries(session, pdb_ids[:mid], sleep)
        right_rows, right_err = fetch_entries(session, pdb_ids[mid:], sleep)
        left_rows.update(right_rows)
        left_err.update(right_err)
        return left_rows, left_err
    out = {}
    errors = {}
    seen = set()
    for entry in data.get("entries") or []:
        if not entry or not entry.get("rcsb_id"):
            continue
        pdb = entry["rcsb_id"].upper()
        seen.add(pdb)
        rows = rows_for_entry(entry)
        if not rows:
            released = (entry.get("rcsb_accession_info") or {}).get("initial_release_date")
            out[pdb] = [dict(EMPTY, pdb_id=pdb, initial_release_date=released)]
            continue
        try:
            attach_unobserved(session, rows, sleep)
            out[pdb] = rows
        except RuntimeError as exc:
            errors[pdb] = str(exc)
    missing = [pdb for pdb in pdb_ids if pdb not in seen and pdb not in errors]
    if missing and len(missing) == len(pdb_ids) and len(pdb_ids) > 1:
        mid = len(pdb_ids) // 2
        left_rows, left_err = fetch_entries(session, pdb_ids[:mid], sleep)
        right_rows, right_err = fetch_entries(session, pdb_ids[mid:], sleep)
        out.update(left_rows)
        out.update(right_rows)
        errors.update(left_err)
        errors.update(right_err)
    elif missing and len(pdb_ids) > 1:
        more_rows, more_err = fetch_entries(session, missing, sleep)
        out.update(more_rows)
        errors.update(more_err)
    elif len(missing) == 1:
        # A successful response with this id absent means it is not in the PDB.
        out[missing[0]] = [dict(EMPTY, pdb_id=missing[0])]
    return out, errors


def commit(jsonl, done_path, pdb, rows):
    payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    fsync_append(jsonl, payload)
    fsync_append(done_path, pdb + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--max-attempts", type=int, default=12)
    ap.add_argument("--streak-limit", type=int, default=25)
    ap.add_argument("--max-ids", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / ".fetch.lock", "a")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another fetch holds this directory; not starting a second writer")
    jsonl = out / "chains.jsonl"
    done_path = out / "done_pdb_ids.txt"
    fail_path = out / "fetch_failures.txt"
    attempt_path = out / "attempts.tsv"

    done = load_ids(done_path) | load_ids(jsonl)
    if done - load_ids(done_path):
        missing = sorted(done - load_ids(done_path))
        fsync_append(done_path, "".join(pdb + "\n" for pdb in missing))
    attempts = {}
    if attempt_path.exists():
        for line in attempt_path.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].isdigit():
                attempts[parts[0].upper()] = int(parts[1])

    todo = []
    for line in Path(args.ids).read_text().splitlines():
        pdb = line.strip().upper()
        if pdb and pdb not in done and attempts.get(pdb, 0) < args.max_attempts:
            todo.append(pdb)
    if args.max_ids:
        todo = todo[:args.max_ids]
    print(f"todo {len(todo):,}  done {len(done):,}", flush=True)
    if not todo:
        print("NOTHING_LEFT", flush=True)
        return

    session = requests.Session()
    session.headers.update({"Content-Type": "application/json",
                            "User-Agent": "template-v6-fetch (academic)"})
    streak = 0
    t0 = time.time()
    n_ok = 0
    n_err = 0
    for start in range(0, len(todo), args.batch):
        chunk = todo[start:start + args.batch]
        got, errors = fetch_entries(session, chunk, args.sleep)
        for pdb, rows in got.items():
            commit(jsonl, done_path, pdb, rows)
            n_ok += 1
        if errors:
            for pdb, exc in errors.items():
                attempts[pdb] = attempts.get(pdb, 0) + 1
                fsync_append(attempt_path, f"{pdb}\t{attempts[pdb]}\t{exc[:200]}\n")
                fsync_append(fail_path, f"{pdb}\t{attempts[pdb]}\t{exc[:200]}\n")
            streak += 1
            n_err += len(errors)
            print(f"FAIL {list(errors)}  streak {streak}", flush=True)
            time.sleep(min(120, 5 * streak))
            if streak >= args.streak_limit:
                print("STREAK_EXIT restart the process; finished ids are safe", flush=True)
                raise SystemExit(75)
        else:
            streak = 0
        if n_ok % 50 == 0 or start + args.batch >= len(todo):
            rate = n_ok / max(time.time() - t0, 1)
            print(f"committed {n_ok:,}/{len(todo):,}  {rate:.2f} pdb/s", flush=True)
        time.sleep(args.sleep)
    if n_err:
        print(f"RETRY_REMAINING {n_err}", flush=True)
        raise SystemExit(75)
    print("fetch_pass_done", flush=True)


if __name__ == "__main__":
    main()
