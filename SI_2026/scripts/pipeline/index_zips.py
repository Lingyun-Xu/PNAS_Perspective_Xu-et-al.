#!/usr/bin/env python3
"""Index uniclust30.a3m members inside s3://openfold/uniclust30_unfiltered zips.

Writes sorted numpy arrays so a numeric cluster id can be fetched with an HTTP range.
"""

import os
import struct
import urllib.request
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

DIR = "/path/to/server_data/neff_v6"
ZIP_LIST = os.path.join(DIR, "unfiltered_zips.tsv")
LOG = os.path.join(DIR, "index_zips.log")

def log(msg):
    line = str(msg)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)

def fetch(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()

def parse_zip(zip_idx, key, size):
    url = "https://openfold.s3.amazonaws.com/" + key
    tail_n = min(size, 128 * 1024)
    tail = fetch(url, size - tail_n, size - 1)
    sig = tail.rfind(b"PK\x05\x06")
    if sig < 0:
        raise RuntimeError(f"no EOCD {key}")
    eocd = tail[sig:]
    nentries = struct.unpack_from("<H", eocd, 10)[0]
    cd_size = struct.unpack_from("<I", eocd, 12)[0]
    cd_off = struct.unpack_from("<I", eocd, 16)[0]
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or nentries == 0xFFFF:
        raise RuntimeError(f"ZIP64 {key}")
    cd = fetch(url, cd_off, cd_off + cd_size - 1)
    ids = array("Q")
    methods = array("H")
    comps = array("I")
    offs = array("Q")
    pos = 0
    while pos + 46 <= len(cd):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_size = struct.unpack_from("<I", cd, pos + 20)[0]
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", cd, pos + 28)
        local_off = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46:pos + 46 + name_len]
        pos += 46 + name_len + extra_len + comment_len
        if not name.endswith(b"uniclust30.a3m"):
            continue
        # .../<numeric_id>/uniclust30.a3m
        folder = name.rsplit(b"/", 2)[-2]
        try:
            cid = int(folder)
        except ValueError:
            continue
        ids.append(cid)
        methods.append(method)
        comps.append(comp_size)
        offs.append(local_off)
    return zip_idx, ids, methods, comps, offs

def main():
    open(LOG, "w").close()
    zips = []
    with open(ZIP_LIST) as fh:
        for line in fh:
            key, size = line.rstrip("\n").split("\t")
            zips.append((key, int(size)))
    log(f"zips {len(zips)}")
    ids = array("Q")
    methods = array("H")
    comps = array("I")
    offs = array("Q")
    zip_idx = array("H")
    done = 0
    failed = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {
            pool.submit(parse_zip, i, key, size): i
            for i, (key, size) in enumerate(zips)
        }
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                _, id_a, meth_a, comp_a, off_a = fut.result()
            except Exception as exc:
                failed.append((i, str(exc)))
                log(f"FAIL {i} {exc}")
                continue
            ids.extend(id_a)
            methods.extend(meth_a)
            comps.extend(comp_a)
            offs.extend(off_a)
            zip_idx.extend(array("H", [i]) * len(id_a))
            done += 1
            if done % 25 == 0:
                log(f"zips_done {done} entries {len(ids)} failed {len(failed)}")
    log(f"parsed zips {done} entries {len(ids)} failed {len(failed)}")
    id_np = np.frombuffer(ids, dtype=np.uint64).copy()
    order = np.argsort(id_np, kind="mergesort")
    id_np = id_np[order]
    np.save(os.path.join(DIR, "msa_ids.npy"), id_np)
    np.save(os.path.join(DIR, "msa_zip.npy"), np.frombuffer(zip_idx, dtype=np.uint16).copy()[order])
    np.save(os.path.join(DIR, "msa_method.npy"), np.frombuffer(methods, dtype=np.uint16).copy()[order])
    np.save(os.path.join(DIR, "msa_compsize.npy"), np.frombuffer(comps, dtype=np.uint32).copy()[order])
    np.save(os.path.join(DIR, "msa_offset.npy"), np.frombuffer(offs, dtype=np.uint64).copy()[order])
    with open(os.path.join(DIR, "zip_keys.txt"), "w") as fh:
        for key, _size in zips:
            fh.write(key + "\n")
    log(f"SAVED unique_check first {int(id_np[0])} last {int(id_np[-1])} n {len(id_np)}")
    # duplicate ids would be adjacent after the sort
    dups = int(np.count_nonzero(id_np[1:] == id_np[:-1])) if len(id_np) else 0
    log(f"DUPLICATE_IDS {dups}")

if __name__ == "__main__":
    main()
