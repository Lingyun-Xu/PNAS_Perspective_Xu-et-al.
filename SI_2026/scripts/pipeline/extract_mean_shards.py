#!/usr/bin/env python3
"""ESM-2 mean embeddings in shards.

<mask> is one token. The mean skips BOS, EOS, padding, and mask tokens, so
unobserved residues do not enter the average. Truncation is by token count
(1022), not by character length. Resume skips ids already listed in manifest.txt.
"""
import argparse
import os
from pathlib import Path

import torch
import esm


def read_fasta(path):
    name, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            yield name, "".join(chunks)


def truncate(alphabet, seq, max_toks):
    toks = alphabet.tokenize(seq)
    return "".join(toks[:max_toks])


def load_done(manifest):
    if not manifest.exists():
        return set()
    return {line.strip() for line in manifest.read_text().splitlines() if line.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="exclusive; 0 means through the end")
    ap.add_argument("--shard-size", type=int, default=8192)
    ap.add_argument("--toks-per-batch", type=int, default=4096)
    ap.add_argument("--max-toks", type=int, default=1022)
    ap.add_argument("--repr-layer", type=int, default=33)
    args = ap.parse_args()
    nthreads = int(os.environ.get("NSLOTS", "4"))
    torch.set_num_threads(nthreads)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.txt"
    done = load_done(manifest)
    skipped_path = out / "skipped_all_mask.txt"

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
        print("nothing to do", flush=True)
        return
    # Similar lengths in a batch avoid padding a short protein out to a long one.
    # Attention cost grows with the square of the padded length.
    records.sort(key=lambda pair: len(pair[1]))
    print(f"length-sorted {records[0][0]}:{len(records[0][1])} .. {records[-1][0]}:{len(records[-1][1])}", flush=True)

    model_data = torch.load(args.model, map_location="cpu")
    # The contact-regression file is not next to this checkpoint, and the mean
    # embedding does not use the contact head.
    model, alphabet = esm.pretrained.load_model_and_alphabet_core(
        Path(args.model).stem, model_data, regression_data=None)
    # Sanity: <mask> must be one token, not six characters.
    probe = alphabet.encode("A<mask>C")
    if alphabet.mask_idx not in probe or len(probe) != 3:
        raise SystemExit(f"<mask> tokenization failed: {probe} mask_idx={alphabet.mask_idx}")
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
    batch, batch_toks = [], 0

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

    def embed_batch(pairs):
        trimmed = [(n, truncate(alphabet, s, args.max_toks)) for n, s in pairs]
        labels, strs, toks = converter(trimmed)
        toks = toks.to(device)
        with torch.no_grad():
            out_m = model(toks, repr_layers=[layer], return_contacts=False)
        rep = out_m["representations"][layer].cpu()
        toks = toks.cpu()
        for i, label in enumerate(labels):
            row = toks[i]
            keep = ((row != alphabet.padding_idx) & (row != alphabet.cls_idx)
                    & (row != alphabet.eos_idx) & (row != alphabet.mask_idx))
            if int(keep.sum()) == 0:
                with skipped_path.open("a") as fh:
                    fh.write(label + "\n")
                continue
            ids.append(label)
            vecs.append(rep[i][keep].mean(0))
            if len(ids) >= args.shard_size:
                save_shard()

    for name, seq in records:
        ntok = min(len(alphabet.tokenize(seq)), args.max_toks)
        if batch and batch_toks + ntok > args.toks_per_batch:
            embed_batch(batch)
            batch, batch_toks = [], 0
        batch.append((name, seq))
        batch_toks += ntok
    if batch:
        embed_batch(batch)
    save_shard()
    print("embed_done", flush=True)


if __name__ == "__main__":
    main()
