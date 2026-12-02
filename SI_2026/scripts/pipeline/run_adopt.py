"""ADOPT (ESM-1b + lasso, CheZoD Z-scores) on a stratified subset of the 48 v6 proteomes.

Subset: superkingdom x MSA-depth quintile x AIUPred disorder tertile, ~20k proteins in total.
ESM-1b runs on the GPU; embeddings stay in memory and go straight into ADOPT's lasso model.
Proteins longer than 1022 residues are scored in overlapping windows; per-residue Z-scores
are averaged where windows overlap (the lasso is linear, so this equals averaging embeddings).

Usage (adopt env):
  python run_adopt.py --test 5          # fp16 vs fp32 check on 5 proteins, prints Z-scores
  python run_adopt.py                    # full subset run, resumable
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as rt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import esm

V6 = Path("/path/to/server_data/afdb_v6/AF2_48_proteomes_v6.parquet")
DISORDER = Path("/path/to/server_data/disorder/disorder_aiupred.parquet")
OUT_DIR = Path("/path/to/server_data/disorder/adopt_parts")
OUT = Path("/path/to/server_data/disorder/disorder_adopt_subset.parquet")
SUBSET = Path("/path/to/server_data/disorder/adopt_subset_ids.csv")
ESM_PT = Path("/path/to/server_data/disorder/tools/esm_models/esm1b_t33_650M_UR50S.pt")
LASSO = Path("/path/to/server_data/disorder/tools/adopt_models/models/lasso_esm-1b_cleared_residue.onnx")
MAX_RES = 1022
STRIDE = 511
Z_DISORDER = 8.0
TOKS_PER_BATCH = 6000
FLUSH_EVERY = 1000


def find_lasso():
    if LASSO.exists():
        return LASSO
    hits = list(LASSO.parents[1].rglob(LASSO.name))
    if not hits:
        raise FileNotFoundError(f"{LASSO.name} not found under {LASSO.parents[1]}")
    return hits[0]


def choose_subset(n_total, seed):
    if SUBSET.exists():
        return pd.read_csv(SUBSET)
    cols = ["afdb_entry_id", "superkingdom", "msa_raw_depth", "length", "proteome_tar"]
    df = pq.read_table(V6, columns=cols).to_pandas()
    df = df[df.superkingdom.notna() & df.msa_raw_depth.notna()]
    df["msa_quintile"] = pd.qcut(np.log10(df.msa_raw_depth.clip(lower=1)), 5, labels=False,
                                 duplicates="drop")
    strata = ["superkingdom", "msa_quintile"]
    if DISORDER.exists():
        dis = pq.read_table(DISORDER, columns=["afdb_entry_id", "frac_disordered"]).to_pandas()
        df = df.merge(dis, on="afdb_entry_id", how="inner")
        df["disorder_tertile"] = pd.qcut(df.frac_disordered.rank(method="first"), 3, labels=False)
        strata.append("disorder_tertile")
    else:
        print("AIUPred results not found; stratifying by superkingdom x MSA quintile only", flush=True)
    n_cells = df.groupby(strata).ngroups
    per_cell = int(np.ceil(n_total / n_cells))
    sub = (df.groupby(strata, group_keys=False)
             .apply(lambda g: g.sample(min(len(g), per_cell), random_state=seed)))
    sub.to_csv(SUBSET, index=False)
    print(f"subset: {len(sub)} proteins from {n_cells} strata ({per_cell} per stratum max)", flush=True)
    return sub


def windows(n):
    if n <= MAX_RES:
        return [(0, n)]
    starts = list(range(0, n - MAX_RES, STRIDE)) + [n - MAX_RES]
    return [(s, s + MAX_RES) for s in sorted(set(starts))]


class Scorer:
    def __init__(self, half=True):
        self.model, self.alphabet = esm.pretrained.load_model_and_alphabet_local(str(ESM_PT))
        self.model = self.model.eval().cuda()
        self.half = half
        self.bc = self.alphabet.get_batch_converter()
        self.sess = rt.InferenceSession(str(find_lasso()), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.outn = self.sess.get_outputs()[0].name

    def lasso(self, reps):
        z = self.sess.run([self.outn], {self.inp: reps.astype(np.float32)})[0]
        return np.asarray(z, dtype=np.float32).reshape(-1)

    @torch.no_grad()
    def embed(self, chunks):
        """chunks: list of (key, seq) with len(seq) <= MAX_RES. Returns {key: (L, 1280) array}."""
        _, _, toks = self.bc(chunks)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            out = self.model(toks.cuda(), repr_layers=[33], return_contacts=False)
        rep = out["representations"][33].float().cpu().numpy()
        return {k: rep[i, 1:len(s) + 1] for i, (k, s) in enumerate(chunks)}

    def score_many(self, items):
        """items: list of (entry, seq). Returns {entry: per-residue Z array}."""
        chunks = []
        for entry, seq in items:
            for s, e in windows(len(seq)):
                chunks.append(((entry, s), seq[s:e]))
        chunks.sort(key=lambda c: len(c[1]))
        z_sum = {entry: np.zeros(len(seq), np.float32) for entry, seq in items}
        z_cnt = {entry: np.zeros(len(seq), np.float32) for entry, seq in items}
        batch, longest = [], 0
        for c in chunks + [None]:
            if c is not None:
                L = len(c[1]) + 2
                if not batch or max(longest, L) * (len(batch) + 1) <= TOKS_PER_BATCH:
                    batch.append(c)
                    longest = max(longest, L)
                    continue
            if batch:
                reps = self.embed(batch)
                for (entry, s), seq in batch:
                    z = self.lasso(reps[(entry, s)])
                    z_sum[entry][s:s + len(seq)] += z
                    z_cnt[entry][s:s + len(seq)] += 1
            batch, longest = ([c], len(c[1]) + 2) if c is not None else ([], 0)
        return {e: z_sum[e] / np.maximum(z_cnt[e], 1) for e in z_sum}


def load_sequences(ids):
    t = pq.read_table(V6, columns=["afdb_entry_id", "AAseq_one_letter_code", "plddt_per_residue"])
    df = t.to_pandas()
    return df[df.afdb_entry_id.isin(set(ids))].set_index("afdb_entry_id")


def summarize(entry, seq, z, plddt):
    plddt = np.asarray(plddt if plddt is not None else [], dtype=np.float32)
    dis = z < Z_DISORDER
    match = len(plddt) == len(z)
    return {
        "afdb_entry_id": entry,
        "adopt_z_per_residue": z.tolist(),
        "frac_disordered_adopt": float(dis.mean()),
        "mean_adopt_z": float(z.mean()),
        "plddt_ordered_adopt": float(plddt[~dis].mean()) if match and (~dis).any() else None,
        "plddt_disordered_adopt": float(plddt[dis].mean()) if match and dis.any() else None,
        "adopt_windowed": len(seq) > MAX_RES,
    }


def test(n):
    if V6.exists():
        t = pq.read_table(V6, columns=["afdb_entry_id", "AAseq_one_letter_code"]).slice(0, 5000)
        seqs = t.to_pandas().sample(n, random_state=0).set_index("afdb_entry_id")
        items = list(zip(seqs.index, seqs.AAseq_one_letter_code))
        items.append(("long_example", (seqs.AAseq_one_letter_code.iloc[0] * 6)[:2500]))
    else:
        items = [("brmid_18890", "SLQDGVRQSRASDKQTLLPNDQLYQPLKDREDDQYSHLQGNQLRRN"),
                 ("ubiquitin", "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG")]
        items.append(("long_example", (items[1][1] * 40)[:2500]))
    t0 = time.time()
    z16 = Scorer(half=True).score_many(items)
    t16 = time.time() - t0
    torch.cuda.empty_cache()
    z32 = Scorer(half=False).score_many(items)
    for entry, seq in items:
        a, b = z16[entry], z32[entry]
        print(f"{entry}: len {len(seq)}, windows {len(windows(len(seq)))}, mean Z fp16 {a.mean():.2f} "
              f"fp32 {b.mean():.2f}, max |diff| {np.abs(a - b).max():.3f}, "
              f"frac Z<8 {np.mean(a < Z_DISORDER):.2f}")
    print(f"fp16 time {t16:.1f}s for {sum(len(s) for _, s in items)} residues")


def run(n_total, seed, chunk):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sub = choose_subset(n_total, seed)
    done = set()
    for p in OUT_DIR.glob("*.parquet"):
        done.update(pq.read_table(p, columns=["afdb_entry_id"]).column(0).to_pylist())
    todo = [e for e in sub.afdb_entry_id if e not in done]
    print(f"{len(done)} already scored, {len(todo)} to go", flush=True)
    if todo:
        seqs = load_sequences(todo)
        scorer = Scorer(half=True)
        t0 = time.time()
        for k in range(0, len(todo), chunk):
            ids = [e for e in todo[k:k + chunk] if e in seqs.index]
            items = [(e, seqs.at[e, "AAseq_one_letter_code"]) for e in ids]
            z = scorer.score_many(items)
            recs = [summarize(e, s, z[e], seqs.at[e, "plddt_per_residue"]) for e, s in items]
            part = OUT_DIR / f"adopt_{int(time.time())}_{k}.parquet"
            pq.write_table(pa.Table.from_pylist(recs), part, compression="zstd")
            n = k + len(ids)
            rate = n / (time.time() - t0)
            print(time.strftime("%H:%M:%S"), f"{n}/{len(todo)} scored, {rate:.1f} proteins/s", flush=True)
    table = pa.concat_tables([pq.read_table(p) for p in sorted(OUT_DIR.glob("*.parquet"))])
    meta = pa.Table.from_pandas(sub.reset_index(drop=True), preserve_index=False)
    merged = table.to_pandas().merge(meta.to_pandas(), on="afdb_entry_id", how="left")
    pq.write_table(pa.Table.from_pandas(merged, preserve_index=False), OUT, compression="zstd")
    print(f"wrote {OUT}: {len(merged)} proteins", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=FLUSH_EVERY)
    ap.add_argument("--test", type=int, default=None)
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", "/path/to/server_data/disorder/tools/torch_home")
    if args.test:
        test(args.test)
    else:
        run(args.n, args.seed, args.chunk)


if __name__ == "__main__":
    main()
