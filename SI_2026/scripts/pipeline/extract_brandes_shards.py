#!/usr/bin/env python3
"""ESM-2 layer-33 means for sequences longer than 1,022 residues.

Each chain is tiled with the Brandes windows. Residue vectors are the
weight-normalized average of the windows that cover them, and the stored
vector is the mean of those residue vectors. Sequences of 1,022 or fewer
are one pass, the same mean as extract_mean_shards.py. Resume skips ids
already listed in manifest.txt.
"""
import os
from pathlib import Path

import numpy as np
import torch
import esm

from brandes_windows import normalized_weights, window_spans
from extract_mean_shards import load_done, read_fasta


def residue_mean(rep, toks, alphabet):
    keep = ((toks != alphabet.padding_idx) & (toks != alphabet.cls_idx)
            & (toks != alphabet.eos_idx) & (toks != alphabet.mask_idx))
    if int(keep.sum()) == 0:
        return None
    return rep[keep].mean(0)


def brandes_vector(window_reps, length, spans):
    weights = normalized_weights(length, spans)
    width = window_reps[0].shape[1]
    acc = np.zeros((length, width), dtype=np.float64)
    for (start, weight), rep in zip(weights, window_reps):
        if rep.shape[0] != len(weight):
            raise RuntimeError(f"window residues {rep.shape[0]} weights {len(weight)}")
        acc[start:start + len(weight)] += rep.astype(np.float64) * weight[:, None]
    return torch.from_numpy(acc.mean(axis=0).astype(np.float32))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=2048)
    ap.add_argument("--toks-per-batch", type=int, default=4096)
    ap.add_argument("--repr-layer", type=int, default=33)
    args = ap.parse_args()
    nthreads = int(os.environ.get("NSLOTS", "4"))
    torch.set_num_threads(nthreads)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.txt"
    done = load_done(manifest)

    records = []
    for i, (name, seq) in enumerate(read_fasta(args.fasta)):
        if i < args.start:
            continue
        if args.end and i >= args.end:
            break
        if name not in done:
            records.append((name, seq))
    print(f"to embed {len(records):,}  threads {nthreads}", flush=True)
    if not records:
        print("embed_done", flush=True)
        return
    records.sort(key=lambda pair: len(pair[1]))
    print(f"length-sorted {records[0][0]}:{len(records[0][1])} .. "
          f"{records[-1][0]}:{len(records[-1][1])}", flush=True)

    model_data = torch.load(args.model, map_location="cpu")
    model, alphabet = esm.pretrained.load_model_and_alphabet_core(
        Path(args.model).stem, model_data, regression_data=None)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"device {device}", flush=True)
    converter = alphabet.get_batch_converter(truncation_seq_length=10**9)
    layer = args.repr_layer

    ids, vecs = [], []
    existing = []
    for p in out.glob("shard_*.pt"):
        try:
            existing.append(int(p.stem.split("_")[1]))
        except ValueError:
            continue
    shard_i = max(existing) + 1 if existing else 0

    def save_shard():
        nonlocal ids, vecs, shard_i
        if not ids:
            return
        emb = torch.stack(vecs).float().cpu()
        path = out / f"shard_{shard_i:05d}.pt"
        tmp = out / f".shard_{shard_i:05d}.pt.tmp"
        torch.save({"ids": list(ids), "emb": emb}, tmp)
        fd = os.open(tmp, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
        os.replace(tmp, path)
        with manifest.open("a") as fh:
            fh.write("\n".join(ids) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(f"wrote {path} {tuple(emb.shape)}", flush=True)
        shard_i += 1
        ids, vecs = [], []

    def forward(batch):
        labels, _strs, toks = converter(batch)
        toks = toks.to(device)
        with torch.no_grad():
            out_m = model(toks, repr_layers=[layer], return_contacts=False)
        rep = out_m["representations"][layer].cpu()
        return rep, toks.cpu()

    def embed_one(name, seq):
        spans = window_spans(len(seq))
        if len(spans) == 1:
            rep, toks = forward([(name, seq)])
            vec = residue_mean(rep[0], toks[0], alphabet)
            if vec is None:
                raise RuntimeError(f"no residues in {name}")
            return vec
        reps = [None] * len(spans)
        batch, batch_toks, which = [], 0, []

        def flush():
            nonlocal batch, batch_toks, which
            if not batch:
                return
            rep, toks = forward(batch)
            for i, idx in enumerate(which):
                start, end = spans[idx]
                piece = rep[i, 1:end - start + 1].numpy()
                if piece.shape[0] != end - start:
                    raise RuntimeError(f"{name} window {idx} length {piece.shape[0]}")
                reps[idx] = piece
            batch, batch_toks, which = [], 0, []

        for idx, (start, end) in enumerate(spans):
            ntok = end - start
            if batch and batch_toks + ntok > args.toks_per_batch:
                flush()
            batch.append((f"{name}_{idx}", seq[start:end]))
            which.append(idx)
            batch_toks += ntok
        flush()
        if any(piece is None for piece in reps):
            raise RuntimeError(f"missing window for {name}")
        return brandes_vector(reps, len(seq), spans)

    for n_done, (name, seq) in enumerate(records, start=1):
        ids.append(name)
        vecs.append(embed_one(name, seq))
        if len(ids) >= args.shard_size:
            save_shard()
        if n_done % 50 == 0 or n_done == len(records):
            print(f"embedded {n_done:,}/{len(records):,} {name} len {len(seq)}", flush=True)
    save_shard()
    print("embed_done", flush=True)


if __name__ == "__main__":
    main()
