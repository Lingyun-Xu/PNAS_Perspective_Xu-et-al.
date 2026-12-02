#!/usr/bin/env python3
"""Template and nearest-PDB Euclidean distances from mean ESM-2 embeddings.

Self chains are removed before the nearest-PDB minimum: a SIFTS chain for this
UniProt, or a PDB sequence with >=99% identity and >=80% coverage of the longer
sequence. d_nearest_asof keeps a chain only when its initial release date is on
or before the latest AF template date (2018-04-30 when the model has no templates).

Each distance keeps the identity of the embedding it used. d_template_min stores
the closest stored template's embedding id, PDB id, and chain. d_template_mean
stores every distinct embedding that entered the average and every stored
template chain that resolved to one of those embeddings. d_nearest_now and
d_nearest_asof store the winning embedding id and a PDB chain that carries it.
The mean is one term per distinct embedding: two stored templates with the same
cleaned sequence contribute one vector, and both PDB chains are listed.
"""
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF_NO_TEMPLATE = date(2018, 4, 30)
ID_VERSION = 1
IDENT_COLS = [
    "template_min_embed_id",
    "template_min_pdb_id",
    "template_min_chain",
    "template_min_pdb_chains",
    "template_mean_embed_ids",
    "template_mean_pdb_chains",
    "templates_unmapped_labels",
    "nearest_now_embed_id",
    "nearest_now_pdb_id",
    "nearest_now_chain",
    "nearest_now_pdb_chains",
    "nearest_asof_embed_id",
    "nearest_asof_pdb_id",
    "nearest_asof_chain",
    "nearest_asof_pdb_chains",
]


def load_emb(directories):
    """Load shards from each directory. A later directory replaces an earlier id."""
    import torch
    index = {}
    ids = []
    for directory in directories:
        paths = sorted(Path(directory).glob("shard_*.pt"))
        if not paths:
            raise SystemExit(f"no shards in {directory}")
        for path in paths:
            obj = torch.load(path, map_location="cpu", weights_only=False)
            for name in obj["ids"]:
                if name not in index:
                    index[name] = len(ids)
                    ids.append(name)
            del obj
    emb = np.empty((len(ids), 1280), dtype=np.float32)
    for directory in directories:
        for path in sorted(Path(directory).glob("shard_*.pt")):
            obj = torch.load(path, map_location="cpu", weights_only=False)
            arr = obj["emb"].float().numpy()
            if arr.shape[1] != 1280:
                raise SystemExit(f"{path} width {arr.shape[1]}")
            for i, name in enumerate(obj["ids"]):
                emb[index[name]] = arr[i]
            del obj, arr
    return emb, index


def parse_date(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value)[:10]
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def to_ord(day):
    return None if day is None else day.toordinal()


def identity_hit(a, b):
    """True when the sequences meet >=99% identity and >=80% coverage of the longer one."""
    if not a or not b:
        return False
    la, lb = len(a), len(b)
    longer = max(la, lb)
    if min(la, lb) / longer < 0.80:
        return False
    if la == lb:
        matches = sum(x == y for x, y in zip(a, b))
        return matches / la >= 0.99 and matches / longer >= 0.80
    import difflib
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    matches = matcher.ratio() * (la + lb) / 2
    return matches / longer >= 0.99 and min(la, lb) / longer >= 0.80


def kmer_index(seqs, k=10):
    index = {}
    for i, seq in enumerate(seqs):
        if len(seq) < k + 5:
            continue
        keys = {seq[len(seq) // 5:len(seq) // 5 + k], seq[len(seq) // 2:len(seq) // 2 + k]}
        for key in keys:
            if len(key) < k:
                continue
            index.setdefault(key, []).append(i)
    return index


def template_key(label):
    text = str(label).strip()
    if "_" not in text or text.endswith("_?"):
        return None
    pdb, auth = text.rsplit("_", 1)
    if not pdb or not auth or auth in {".", "?"}:
        return None
    return f"{pdb.upper()}_{auth}"


def jdump(items):
    return json.dumps(items, separators=(",", ":"))


def masked_argmin(values, mask):
    """Index of the smallest finite value where mask is true."""
    if not np.any(mask):
        return None
    return int(np.argmin(np.where(mask, values, np.inf)))


def eligible_chains(items, owned, cutoff_ord=None):
    """Chains on a winning embedding that are allowed to represent it."""
    kept = []
    for pdb, auth, day in items:
        if (pdb, auth) in owned:
            continue
        if cutoff_ord is not None and (day is None or day.toordinal() > cutoff_ord):
            continue
        kept.append((pdb, auth, day))
    return kept


def earliest_chain(items):
    chosen = None
    for item in items:
        day = item[2]
        if chosen is None or (day is not None and (chosen[2] is None or day < chosen[2])):
            chosen = item
    return chosen


def blank_ident(n):
    return {col: [""] * n for col in IDENT_COLS}


def labels_of(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, str):
        return list(json.loads(raw) or [])
    return list(raw or [])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--af", required=True)
    ap.add_argument("--af-emb", nargs="+", required=True,
                    help="short AF shard dirs, then the long Brandes dir last")
    ap.add_argument("--pdb-map", required=True)
    ap.add_argument("--pdb-emb", nargs="+", required=True,
                    help="short PDB shard dirs, then the long Brandes dir last")
    ap.add_argument("--sifts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--query-chunk", type=int, default=256)
    args = ap.parse_args()

    af_emb, af_index = load_emb(args.af_emb)
    pdb_emb, pdb_index = load_emb(args.pdb_emb)
    queries = pd.read_parquet(args.af)
    chains = pd.read_parquet(args.pdb_map)
    print(f"AF emb {af_emb.shape}  PDB emb {pdb_emb.shape}  queries {len(queries):,}", flush=True)

    id_col = "embed_id" if "embed_id" in chains.columns else "masked_id"
    chains = chains[chains[id_col].isin(pdb_index)].copy()
    chains["row"] = chains[id_col].map(pdb_index)
    chains["released"] = chains.initial_release_date.map(parse_date)
    chains["tpl"] = chains.pdb_id.str.upper() + "_" + chains.auth_asym_id.astype(str)
    tpl_to_rows = {}
    for tpl, row in zip(chains.tpl.tolist(), chains.row.tolist()):
        tpl_to_rows.setdefault(tpl, set()).add(int(row))

    # One representative date per embedding row: every chain that produced it.
    row_chains = [[] for _ in range(len(pdb_emb))]
    row_seq = [None] * len(pdb_emb)
    row_eid = [None] * len(pdb_emb)
    for row, pdb, auth, released, seq, eid in zip(
            chains.row.tolist(), chains.pdb_id.tolist(), chains.auth_asym_id.tolist(),
            chains.released.tolist(), chains.sequence_clean.tolist(), chains[id_col].tolist()):
        row_chains[int(row)].append((str(pdb).upper(), str(auth), released))
        row_seq[int(row)] = seq
        row_eid[int(row)] = str(eid)
    present = [i for i, chains_i in enumerate(row_chains) if chains_i]
    pdb_emb = pdb_emb[present]
    old_to_new = {old: new for new, old in enumerate(present)}
    row_chains = [row_chains[i] for i in present]
    row_seq = [row_seq[i] for i in present]
    row_eid = [row_eid[i] for i in present]
    tpl_to_rows = {k: {old_to_new[r] for r in v if r in old_to_new} for k, v in tpl_to_rows.items()}
    mcount = len(pdb_emb)
    row_min_ord = np.full(mcount, 10**9, dtype=np.int32)
    for i, items in enumerate(row_chains):
        ords = [d.toordinal() for _, _, d in items if d is not None]
        if ords:
            row_min_ord[i] = min(ords)
    print(f"PDB rows with a chain {mcount:,}", flush=True)

    sifts = pd.read_csv(args.sifts, sep="\t", dtype=str)
    sifts["PDB"] = sifts.PDB.str.upper()
    self_chains = {}
    for acc, pdb, chain in zip(sifts.SP_PRIMARY, sifts.PDB, sifts.CHAIN):
        self_chains.setdefault(acc, set()).add((pdb, str(chain)))

    # Exact-sequence self rows, plus a small k-mer shortlist for the 99% test.
    seq_to_rows = {}
    for i, seq in enumerate(row_seq):
        if seq:
            seq_to_rows.setdefault(seq, []).append(i)
    unique_seqs = list(seq_to_rows.keys())
    kmers = kmer_index(unique_seqs)

    def near_rows(seq):
        rows = set(seq_to_rows.get(seq, ()))
        if len(seq) < 15:
            return rows
        keys = [seq[len(seq) // 5:len(seq) // 5 + 10], seq[len(seq) // 2:len(seq) // 2 + 10]]
        hits = []
        for key in keys:
            hits.extend(kmers.get(key, [])[:40])
        seen = set()
        for j in hits:
            if j in seen:
                continue
            seen.add(j)
            other = unique_seqs[j]
            if other != seq and identity_hit(seq, other):
                rows.update(seq_to_rows[other])
        return rows

    chain_rows = {}
    for i, items in enumerate(row_chains):
        for pdb, auth, _day in items:
            chain_rows.setdefault((pdb, auth), []).append(i)

    def sifts_forbidden(acc):
        owned = self_chains.get(acc)
        if not owned:
            return set()
        hit = set()
        for key in owned:
            hit.update(chain_rows.get(key, ()))
        bad = set()
        for i in hit:
            if all((p, a) in owned for p, a, _ in row_chains[i]):
                bad.add(i)
        return bad

    def asof_adjust(acc):
        """Earliest non-self release for rows that mix this accession's chains with others."""
        owned = self_chains.get(acc)
        if not owned:
            return {}
        hit = set()
        for key in owned:
            hit.update(chain_rows.get(key, ()))
        adjust = {}
        for i in hit:
            items = row_chains[i]
            if all((p, a) in owned for p, a, _ in items):
                continue
            ords = [d.toordinal() for p, a, d in items if d is not None and (p, a) not in owned]
            adjust[i] = min(ords) if ords else 10**9
        return adjust

    q_emb_rows = []
    keep_pos = []
    for i, sid in enumerate(queries.seq_id.tolist()):
        if sid in af_index:
            q_emb_rows.append(af_index[sid])
            keep_pos.append(i)
    queries = queries.iloc[keep_pos].reset_index(drop=True)
    Q = af_emb[np.array(q_emb_rows)]
    print(f"queries with embeddings {len(queries):,}", flush=True)

    n = len(queries)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = dest.with_suffix(".ckpt.npz")
    ident_path = dest.with_suffix(".idents.parquet")
    head = str(queries.db_accession.iloc[0]) if n else ""
    d_tmin = np.full(n, np.nan, dtype=np.float32)
    d_tmean = np.full(n, np.nan, dtype=np.float32)
    n_emb_tpl = np.zeros(n, dtype=np.int32)
    n_unmapped = np.zeros(n, dtype=np.int32)
    cutoff_ord = np.full(n, CUTOFF_NO_TEMPLATE.toordinal(), dtype=np.int32)
    ident = blank_ident(n)
    nearest_done = 0
    resumed = False
    if ckpt_path.exists() and ident_path.exists():
        ck = np.load(ckpt_path)
        version = int(ck["id_version"]) if "id_version" in ck.files else 0
        if version == ID_VERSION and int(ck["n"]) == n and str(ck["head"]) == head:
            idf = pd.read_parquet(ident_path)
            if len(idf) == n and all(col in idf.columns for col in IDENT_COLS):
                d_tmin, d_tmean = ck["d_tmin"], ck["d_tmean"]
                n_emb_tpl, n_unmapped = ck["n_emb_tpl"], ck["n_unmapped"]
                cutoff_ord = ck["cutoff_ord"]
                nearest_done = int(ck["nearest_done"])
                for col in IDENT_COLS:
                    ident[col] = idf[col].fillna("").astype(str).tolist()
                resumed = True
                print(f"resume nearest at {nearest_done:,}/{n:,}", flush=True)
            else:
                print("identity checkpoint does not match this query table; starting over", flush=True)
        else:
            print("checkpoint does not match this query table; starting over", flush=True)
    if not resumed:
        nearest_done = 0
        ident = blank_ident(n)
        for i, raw in enumerate(queries.template_chains.tolist()):
            labels = labels_of(raw)
            if not labels:
                continue
            order, latest = [], None
            seen = set()
            labels_for_row = {}
            unmapped = []
            missing = 0
            for label in labels:
                key = template_key(label)
                if key is None:
                    missing += 1
                    unmapped.append(f"{label}|bad_label")
                    continue
                hit = tpl_to_rows.get(key)
                if not hit:
                    missing += 1
                    unmapped.append(f"{key}|not_in_map")
                    continue
                for row in hit:
                    if row not in seen:
                        seen.add(row)
                        order.append(row)
                        labels_for_row[row] = []
                    if key not in labels_for_row[row]:
                        labels_for_row[row].append(key)
                pdb, auth = key.rsplit("_", 1)
                days = []
                for row in hit:
                    days.extend(
                        d for p, a, d in row_chains[row]
                        if p == pdb and a == auth and d is not None
                    )
                if not days:
                    sub = chains.loc[chains.pdb_id.str.upper() == pdb, "released"]
                    days = [d for d in sub.tolist() if d is not None]
                for day in days:
                    if latest is None or day > latest:
                        latest = day
            n_unmapped[i] = missing
            n_emb_tpl[i] = len(order)
            if unmapped:
                ident["templates_unmapped_labels"][i] = jdump(unmapped)
            if order:
                vecs = pdb_emb[np.asarray(order, dtype=np.int64)]
                diff = vecs - Q[i]
                dist = np.sqrt((diff * diff).sum(axis=1))
                win_at = int(dist.argmin())
                win = order[win_at]
                chain_list = labels_for_row[win]
                pdb_id, auth = chain_list[0].rsplit("_", 1)
                d_tmin[i] = dist[win_at]
                d_tmean[i] = dist.mean()
                ident["template_min_embed_id"][i] = row_eid[win] or ""
                ident["template_min_pdb_id"][i] = pdb_id
                ident["template_min_chain"][i] = auth
                ident["template_min_pdb_chains"][i] = jdump(chain_list)
                ident["template_mean_embed_ids"][i] = jdump([row_eid[r] or "" for r in order])
                mean_chains = []
                for row in order:
                    mean_chains.extend(labels_for_row[row])
                ident["template_mean_pdb_chains"][i] = jdump(mean_chains)
            if latest is not None:
                cutoff_ord[i] = latest.toordinal()
            elif labels:
                cutoff_ord[i] = CUTOFF_NO_TEMPLATE.toordinal()
            if i and i % 100000 == 0:
                print(f"templates {i:,}/{n:,}", flush=True)
        print(f"templates {n:,}/{n:,}", flush=True)

    def save_idents():
        tmp = ident_path.with_suffix(".parquet.tmp")
        pd.DataFrame(ident).to_parquet(tmp, index=False)
        tmp.replace(ident_path)

    def save_ckpt(done):
        np.savez(ckpt_path, n=np.int64(n), head=np.array(head), nearest_done=np.int64(done),
                 id_version=np.int64(ID_VERSION),
                 d_tmin=d_tmin, d_tmean=d_tmean, n_emb_tpl=n_emb_tpl, n_unmapped=n_unmapped,
                 cutoff_ord=cutoff_ord, d_now=d_now, d_asof=d_asof)
        save_idents()

    def record_neighbor(prefix, query_i, win, acc, cutoff):
        owned = self_chains.get(acc, ())
        kept = eligible_chains(row_chains[win], owned, cutoff)
        rep = earliest_chain(kept)
        ident[f"{prefix}_embed_id"][query_i] = row_eid[win] or ""
        if rep is None:
            return
        ident[f"{prefix}_pdb_id"][query_i] = rep[0]
        ident[f"{prefix}_chain"][query_i] = rep[1]
        ident[f"{prefix}_pdb_chains"][query_i] = jdump([f"{pdb}_{auth}" for pdb, auth, _day in kept])

    pdb_norm = (pdb_emb * pdb_emb).sum(axis=1).astype(np.float32)
    if resumed:
        d_now = ck["d_now"]
        d_asof = ck["d_asof"]
    else:
        d_now = np.full(n, np.nan, dtype=np.float32)
        d_asof = np.full(n, np.nan, dtype=np.float32)
        save_ckpt(0)
    # Cache identity-forbidden rows by sequence id. SIFTS forbids are per accession.
    ident_cache = {}
    asof_cache = {}
    for start in range(nearest_done, n, args.query_chunk):
        sl = slice(start, min(n, start + args.query_chunk))
        q = Q[sl]
        d2 = q @ pdb_emb.T
        d2 *= -2
        d2 += (q * q).sum(axis=1, keepdims=True)
        d2 += pdb_norm
        np.maximum(d2, 0, out=d2)
        dist = np.sqrt(d2, dtype=np.float32)
        accs = queries.db_accession.iloc[sl].tolist()
        seqs = queries.sequence.iloc[sl].tolist()
        for j, (acc, seq) in enumerate(zip(accs, seqs)):
            if seq not in ident_cache:
                ident_cache[seq] = near_rows(seq)
            forbid = set(ident_cache[seq])
            forbid |= sifts_forbidden(acc)
            row = dist[j]
            if forbid:
                row = row.copy()
                row[list(forbid)] = np.inf
            finite = np.isfinite(row) & (row < np.inf)
            win_now = masked_argmin(row, finite)
            if win_now is not None:
                d_now[start + j] = row[win_now]
                record_neighbor("nearest_now", start + j, win_now, acc, None)
            allow = row_min_ord <= cutoff_ord[start + j]
            if acc not in asof_cache:
                asof_cache[acc] = asof_adjust(acc)
            adjust = asof_cache[acc]
            if adjust:
                allow = allow.copy()
                idx = np.fromiter(adjust.keys(), dtype=np.int64)
                ords = np.fromiter((adjust[i] for i in idx), dtype=np.int32, count=len(idx))
                allow[idx] = ords <= cutoff_ord[start + j]
            # Fully self rows are already +inf. Mixed rows use the earliest non-self date.
            ok = allow & np.isfinite(row) & (row < np.inf)
            win_asof = masked_argmin(row, ok)
            if win_asof is not None:
                d_asof[start + j] = row[win_asof]
                record_neighbor("nearest_asof", start + j, win_asof, acc, int(cutoff_ord[start + j]))
        done_rows = min(n, start + args.query_chunk)
        if done_rows % (args.query_chunk * 20) == 0 or done_rows == n:
            save_ckpt(done_rows)
        print(f"nearest {done_rows:,}/{n:,}", flush=True)

    out = queries[["db_accession", "plddt_global", "tax_group7", "in_pdb", "n_templates", "organism_scientific"]].copy()
    out["d_template_min"] = d_tmin
    out["template_min_embed_id"] = ident["template_min_embed_id"]
    out["template_min_pdb_id"] = ident["template_min_pdb_id"]
    out["template_min_chain"] = ident["template_min_chain"]
    out["template_min_pdb_chains"] = ident["template_min_pdb_chains"]
    out["d_template_mean"] = d_tmean
    out["template_mean_embed_ids"] = ident["template_mean_embed_ids"]
    out["template_mean_pdb_chains"] = ident["template_mean_pdb_chains"]
    out["n_templates_embedded"] = n_emb_tpl
    out["templates_unmapped"] = n_unmapped
    out["templates_unmapped_labels"] = ident["templates_unmapped_labels"]
    out["d_nearest_now"] = d_now
    out["nearest_now_embed_id"] = ident["nearest_now_embed_id"]
    out["nearest_now_pdb_id"] = ident["nearest_now_pdb_id"]
    out["nearest_now_chain"] = ident["nearest_now_chain"]
    out["nearest_now_pdb_chains"] = ident["nearest_now_pdb_chains"]
    out["d_nearest_asof"] = d_asof
    out["nearest_asof_embed_id"] = ident["nearest_asof_embed_id"]
    out["nearest_asof_pdb_id"] = ident["nearest_asof_pdb_id"]
    out["nearest_asof_chain"] = ident["nearest_asof_chain"]
    out["nearest_asof_pdb_chains"] = ident["nearest_asof_pdb_chains"]
    out["d_gap_now"] = out.d_template_min - out.d_nearest_now
    out["d_gap_asof"] = out.d_template_min - out.d_nearest_asof
    for col in IDENT_COLS:
        out[col] = out[col].map(lambda v: None if v == "" else v)
    out.to_parquet(dest, index=False)
    zero = int((out.n_templates.fillna(0) == 0).sum())
    print(f"wrote {dest}  rows {len(out):,}  zero-template {zero:,}", flush=True)


if __name__ == "__main__":
    main()
