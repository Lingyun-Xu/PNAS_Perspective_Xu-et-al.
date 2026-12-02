"""Fetch OpenProteinSet uniclust30 MSAs by numeric cluster id (HTTP range requests) and compute Neff on the GPU.

Neff follows MSA_depth_calculation.py (2024): a3m lowercase insertions removed, 21 states (gap included,
unknown -> gap), pairwise identity = identical columns / alignment length, Neff = sum_i 1 / #{j: id(i,j) >= 0.8},
Neff/len = Neff / query length. Identity counts are accumulated over column blocks of <= 2048 so fp16 matmuls
stay exact.

Raw deflate members are kept under --store (zlib.decompress(data, -15) restores the a3m).
Resumable: ids already in --out are skipped.

Usage: python fetch_neff.py --ids ids.txt --out neff_by_cluster.tsv [--store /path/to/server_data/neff_v6/a3m]
"""
import argparse
import os
import queue
import string
import struct
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

DIR = "/path/to/server_data/neff_v6/"
ALPHABET = "ARNDCQEGHILKMFPSTWYV-"
LUT = np.full(256, 20, dtype=np.int64)
for k, a in enumerate(ALPHABET):
    LUT[ord(a)] = k
RM_LC = bytes.maketrans(b"", b"")
LOWER = string.ascii_lowercase.encode()
COL_BLOCK = 2048
ROW_BLOCK = 4096


def fetch(url, a, b, tries=6):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2 ** t)


def parse_a3m(text: bytes):
    seqs, buf = [], []
    for line in text.split(b"\n"):
        if not line or line.startswith(b"#"):
            continue
        if line.startswith(b">"):
            if buf:
                seqs.append(b"".join(buf))
                buf = []
            continue
        buf.append(line.translate(RM_LC, LOWER))
    if buf:
        seqs.append(b"".join(buf))
    return seqs


@torch.no_grad()
def _neff(idx, length, seq_id, device, row_block, col_block):
    n = idx.shape[0]
    dtype = torch.float16 if device == "cuda" else torch.float32
    counts = torch.zeros(n, dtype=torch.float32, device=device)
    thresh = seq_id * length
    blocks = [torch.nn.functional.one_hot(idx[:, c0:c0 + col_block], 21).to(dtype).reshape(n, -1)
              for c0 in range(0, length, col_block)]
    for r0 in range(0, n, row_block):
        ident = torch.zeros(min(row_block, n - r0), n, dtype=torch.float32, device=device)
        for oh in blocks:
            ident += (oh[r0:r0 + row_block] @ oh.T).float()
        counts[r0:r0 + row_block] = (ident >= thresh - 1e-3).sum(1).float()
    return float((1.0 / counts).sum())


def neff_gpu(seqs, seq_id=0.8):
    """Returns (neff, n_sequences, query_length, device_used)."""
    length = len(seqs[0])
    seqs = [s for s in seqs if len(s) == length]
    arr = np.frombuffer(b"".join(seqs), dtype=np.uint8).reshape(len(seqs), length)
    idx = torch.from_numpy(LUT[arr])
    n = idx.shape[0]
    for row_block, col_block in ((ROW_BLOCK, COL_BLOCK), (512, 512)):
        try:
            return _neff(idx.cuda(), length, seq_id, "cuda", row_block, col_block), n, length, "cuda"
        except RuntimeError as exc:
            if "out of memory" not in str(exc):
                raise
            torch.cuda.empty_cache()
    return _neff(idx, length, seq_id, "cpu", 1024, 256), n, length, "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", default="/path/to/server_data/neff_v6/a3m")
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    ids = np.load(DIR + "msa_ids.npy")
    zips = np.load(DIR + "msa_zip.npy")
    meth = np.load(DIR + "msa_method.npy")
    comp = np.load(DIR + "msa_compsize.npy")
    offs = np.load(DIR + "msa_offset.npy")
    keys = open(DIR + "zip_keys.txt").read().splitlines()

    want = sorted({int(x) for x in open(args.ids).read().split()})
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as fh:
            next(fh, None)
            done = {int(l.split("\t", 1)[0]) for l in fh
                    if l.rstrip("\n").endswith(("\tok", "\tno_msa", "\tok_cpu"))}
    todo = [w for w in want if w not in done]
    print(f"ids {len(want):,} done {len(done):,} todo {len(todo):,}", flush=True)
    os.makedirs(args.store, exist_ok=True)

    def get(cid):
        i = int(np.searchsorted(ids, np.uint64(cid)))
        if i >= len(ids) or int(ids[i]) != cid:
            return cid, None, "no_msa"
        path = os.path.join(args.store, f"{cid % 1000:03d}", f"{cid}.deflate")
        if os.path.exists(path):
            raw = open(path, "rb").read()
        else:
            url = "https://openfold.s3.amazonaws.com/" + keys[zips[i]]
            off, size = int(offs[i]), int(comp[i])
            hdr = fetch(url, off, off + 511)
            if hdr[:4] != b"PK\x03\x04":
                return cid, None, "bad_header"
            n_len, e_len = struct.unpack_from("<HH", hdr, 26)
            start = off + 30 + n_len + e_len
            raw = fetch(url, start, start + size - 1) if size else b""
            if meth[i] == 0:
                raw = zlib.compress(raw, 6)[2:-4]
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(raw)
            os.replace(tmp, path)
        return cid, zlib.decompress(raw, -15), "ok"

    q = queue.Queue(maxsize=64)

    def producer():
        with ThreadPoolExecutor(args.threads) as pool:
            for start in range(0, len(todo), 4 * args.threads):
                for res in pool.map(get_safe, todo[start:start + 4 * args.threads]):
                    q.put(res)
        q.put(None)

    def get_safe(cid):
        try:
            return get(cid)
        except Exception as exc:
            return cid, None, f"fetch_error:{str(exc)[:60]}"

    threading.Thread(target=producer, daemon=True).start()
    new = not os.path.exists(args.out)
    t0, k = time.time(), 0
    with open(args.out, "a") as out:
        if new:
            out.write("rep_id\tneff\tneff_per_len\tn_sequences\tquery_length\tquery_header\tstatus\n")
        while True:
            item = q.get()
            if item is None:
                break
            cid, text, status = item
            row = [cid, "", "", "", "", "", status]
            if text is not None:
                try:
                    header = text.split(b"\n", 1)[0].decode("ascii", "replace")[1:60].replace("\t", " ")
                    seqs = parse_a3m(text)
                    neff, n, length, dev = neff_gpu(seqs)
                    row = [cid, f"{neff:.4f}", f"{neff / length:.6f}", n, length, header,
                           "ok" if dev == "cuda" else "ok_cpu"]
                except Exception as exc:
                    row[-1] = f"neff_error:{str(exc)[:60]}"
            out.write("\t".join(map(str, row)) + "\n")
            k += 1
            if k % 2000 == 0:
                out.flush()
                rate = k / (time.time() - t0)
                print(f"{k:,}/{len(todo):,} {rate:.1f}/s eta {(len(todo) - k) / rate / 3600:.1f} h", flush=True)
    print("DONE", k, flush=True)


if __name__ == "__main__":
    main()
