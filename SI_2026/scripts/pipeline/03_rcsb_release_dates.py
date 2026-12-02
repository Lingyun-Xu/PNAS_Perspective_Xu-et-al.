"""RCSB Search API: PDB IDs per initial-release-date window and per X-ray / cryo-EM resolution bin.

One request at a time with a pause in between. Output (meta/):
  rcsb_release_windows.tsv   pdb_id, window_start, window_end   (quarterly windows from 2018-05-01)
  rcsb_resolution_bins.tsv   pdb_id, method, res_bin             (X-RAY DIFFRACTION / ELECTRON MICROSCOPY)
  rcsb_queries.log           query, total_count, UTC time
Usage: python 03_rcsb_release_dates.py
"""
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests

URL = "https://search.rcsb.org/rcsbsearch/v2/query"
META = Path("/path/to/server_data/sifts_accuracy/meta")
HEADERS = {"User-Agent": "sifts-accuracy-probe (academic; single client)"}
CUTOFF = "2018-04-30"
RES_BINS = [(0.0, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5)]


def terminal(attr, op, value):
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": attr, "operator": op, "value": value}}


def search(query, label, log):
    body = {"query": query, "return_type": "entry", "request_options": {"return_all_hits": True}}
    for attempt in range(3):
        r = requests.post(URL, json=body, headers=HEADERS, timeout=300)
        if r.status_code == 204:
            ids = []
            break
        if r.ok:
            ids = [x["identifier"] for x in r.json().get("result_set", [])]
            break
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"{label}: HTTP {r.status_code} {r.text[:300]}")
    log.write(f"{label}\t{len(ids)}\t{datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
    log.flush()
    print(f"{label}: {len(ids):,}", flush=True)
    time.sleep(1.0)
    return ids


def quarters(start, end):
    d = start
    while d < end:
        m = d.month + 3
        nxt = date(d.year + (m - 1) // 12, (m - 1) % 12 + 1, 1)
        yield d, nxt
        d = nxt


def main():
    with open(META / "rcsb_queries.log", "a") as log:
        after = set(search(terminal("rcsb_accession_info.initial_release_date", "greater", CUTOFF),
                           f"released_after_{CUTOFF}", log))
        n_win = 0
        with open(META / "rcsb_release_windows.tsv.part", "w") as out:
            out.write("pdb_id\twindow_start\twindow_end\n")
            # first window starts the day after the cutoff (no PDB release falls on 2018-04-30 itself)
            for a, b in quarters(date(2018, 5, 1), date(2027, 1, 1)):
                q = terminal("rcsb_accession_info.initial_release_date", "range",
                             {"from": a.isoformat(), "to": b.isoformat(),
                              "include_lower": True, "include_upper": False})
                ids = search(q, f"released_{a}_{b}", log)
                n_win += len(ids)
                out.writelines(f"{i}\t{a}\t{b}\n" for i in ids)
        (META / "rcsb_release_windows.tsv.part").rename(META / "rcsb_release_windows.tsv")
        print(f"windows total {n_win:,} vs 'greater than cutoff' {len(after):,}", flush=True)

        with open(META / "rcsb_resolution_bins.tsv.part", "w") as out:
            out.write("pdb_id\tmethod\tres_bin\n")
            for method in ("X-RAY DIFFRACTION", "ELECTRON MICROSCOPY"):
                for lo, hi in RES_BINS:
                    nodes = [terminal("exptl.method", "exact_match", method),
                             terminal("rcsb_entry_info.resolution_combined", "less_or_equal", hi)]
                    if lo > 0:
                        nodes.append(terminal("rcsb_entry_info.resolution_combined", "greater", lo))
                    ids = search({"type": "group", "logical_operator": "and", "nodes": nodes},
                                 f"{method}_{lo}-{hi}", log)
                    out.writelines(f"{i}\t{method}\t{lo}-{hi}\n" for i in ids)
        (META / "rcsb_resolution_bins.tsv.part").rename(META / "rcsb_resolution_bins.tsv")


if __name__ == "__main__":
    main()
