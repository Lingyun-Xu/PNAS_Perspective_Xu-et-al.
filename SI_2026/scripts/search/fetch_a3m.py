#!/usr/bin/env python3
"""Download uniclust30.a3m files for representative accessions that are not local."""

import csv
import glob
import os
import struct
import sys
import zlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

DIR = "/path/to/server_data/msa_depth_48"
LOCAL = "/path/to/server_data/work/openproteinset/uniclust30"
A3M_DIR = os.path.join(DIR, "a3m")
MAP = os.path.join(DIR, "cluster_map.tsv")
INDEX_DIR = os.path.join(DIR, "acc_index")
LOG = os.path.join(DIR, "fetch_a3m.log")

def log(msg):
    with open(LOG, "a") as fh:
        fh.write(str(msg) + "\n")
    print(msg, flush=True)

def fetch_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()

def extract_member(url, local_off, comp_size, method):
    hdr = fetch_range(url, local_off, local_off + 511)
    if hdr[:4] != b"PK\x03\x04":
        raise RuntimeError("bad local header")
    name_len, extra_len = struct.unpack_from("<HH", hdr, 26)
    data_off = local_off + 30 + name_len + extra_len
    if comp_size == 0:
        return b""
    raw = fetch_range(url, data_off, data_off + comp_size - 1)
    if method == 0:
        return raw
    if method == 8:
        return zlib.decompress(raw, -15)
    raise RuntimeError(f"compression {method}")

def main():
    os.makedirs(A3M_DIR, exist_ok=True)
    open(LOG, "w").close()
    keys = open(os.path.join(DIR, "zip_keys.txt")).read().splitlines()
    needed = {}
    with open(MAP, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rep = row["representative"]
            if not rep or row["how"] == "unclustered":
                continue
            local = os.path.join(LOCAL, rep, "a3m", "uniclust30.a3m")
            dest = os.path.join(A3M_DIR, rep + ".a3m")
            if os.path.isfile(local) or (os.path.isfile(dest) and os.path.getsize(dest) > 0):
                continue
            needed[rep] = dest
    log(f"to_download {len(needed)}")
    locs = {}
    for path in sorted(glob.glob(os.path.join(INDEX_DIR, "*.tsv"))):
        with open(path) as fh:
            for line in fh:
                acc, idx, off, comp, method = line.rstrip("\n").split("\t")
                if acc in needed and acc not in locs:
                    locs[acc] = (int(idx), int(off), int(comp), int(method))
        if len(locs) == len(needed):
            break
    missing = set(needed) - set(locs)
    log(f"located {len(locs)} missing_from_openfold {len(missing)}")
    with open(os.path.join(DIR, "missing_from_openfold.txt"), "w") as fh:
        for acc in sorted(missing):
            fh.write(acc + "\n")

    def one(acc):
        idx, off, comp, method = locs[acc]
        url = "https://openfold.s3.amazonaws.com/" + keys[idx]
        data = extract_member(url, off, comp, method)
        tmp = needed[acc] + ".partial"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, needed[acc])
        return len(data)

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(one, acc): acc for acc in locs}
        for fut in as_completed(futs):
            acc = futs[fut]
            try:
                fut.result()
                ok += 1
            except Exception as exc:
                fail += 1
                log(f"FAIL {acc} {exc}")
            if (ok + fail) % 500 == 0:
                log(f"progress ok {ok} fail {fail}")
    log(f"DONE ok {ok} fail {fail} missing_from_openfold {len(missing)}")

if __name__ == "__main__":
    main()
