"""Euclidean distances between ESM-2 mean embeddings, computed as in the selection code (float32 dot products and squared
norms, chunked). Shared by fig4_v6_selection.py; set2_selection_states.py carries the same functions."""
import time

import numpy as np

CHUNK = 2048


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def distances(q, lib, q_norm, lib_norm):
    """distances from every row of q to every row of lib, given their squared norms"""
    d2 = q @ lib.T
    d2 *= np.float32(-2)
    d2 += q_norm[:, None]
    d2 += lib_norm
    np.maximum(d2, 0, out=d2)
    return np.sqrt(d2, out=d2)


def sq_norm(x):
    return np.einsum("ij,ij->i", x, x).astype(np.float32)


def min_to(query, lib, tag=None):
    """distance from every query row to its nearest library row (inf for an empty library)"""
    out = np.full(len(query), np.inf, dtype=np.float32)
    if len(lib) == 0:
        return out
    qn, ln = sq_norm(query), sq_norm(lib)
    for s in range(0, len(query), CHUNK):
        e = min(len(query), s + CHUNK)
        out[s:e] = distances(query[s:e], lib, qn[s:e], ln).min(axis=1)
    if tag:
        log(f"min {tag}: {len(query):,} x {len(lib):,}")
    return out


def pool_sums(emb):
    """sum of the distances from every row to all rows (its own zero distance included)"""
    n, norm = len(emb), sq_norm(emb)
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        out[s:e] = distances(emb[s:e], emb, norm[s:e], norm).sum(axis=1, dtype=np.float64)
    return out
