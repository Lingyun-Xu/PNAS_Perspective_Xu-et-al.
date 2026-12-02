#!/usr/bin/env python3
"""Protein chains to one FASTA of unique complete sequences.

Keeps polymer_type Protein. Applies the modified-residue map, then leaves out
a sequence ESM still cannot encode. Does not insert <mask> and does not drop a
chain because residues were unobserved. Short and long FASTA files share one
id space. Long means more than 1,022 residues.

ACE and NH2 are caps and are deleted. MEN, PTR, and DLE are non-canonical
amino acids: MEN to N, PTR (phosphotyrosine) to Y, DLE to L. Other
parenthetical codes are translated from residue_parents.tsv when the PDB
chemical dictionary gives a parent amino acid, including multi-letter
expansions such as CRO to TYG. A code with no parent amino acid is X. With --recover, sequences already in
pdb_short.fasta, pdb_long.fasta, and an existing recovered FASTA keep their
ids. Those files' existing records are not rewritten. Only newly encodable
sequences are appended.
"""
import hashlib
import os
import re
from pathlib import Path

import pandas as pd

from build_pdb_fasta import PAREN, load_chains

ALLOWED = set("ACDEFGHIKLMNPQRSTVWYXBZUO")
OLD_REPLACEMENT = {
    "MSE": "M", "CME": "C", "MLY": "K", "SNN": "K", "SEP": "S", "TPO": "T", "LLP": "K",
    "UNK": "X", "OCS": "C", "KCR": "K", "CSO": "C", "PCA": "Q", "HYP": "P", "FME": "M",
    "CSD": "C", "M3L": "K", "M2L": "K", "MLZ": "K", "KCX": "K", "SME": "M",
}
DELETE = {"ACE", "NH2"}
HAND_REPLACEMENT = {"MEN": "N", "PTR": "Y", "DLE": "L"}


def load_parent_replacements(path=None):
    """PDB chemical-component parents. A row is used only when action is map."""
    path = Path(path) if path else Path(__file__).with_name("residue_parents.tsv")
    if not path.exists():
        raise SystemExit(f"missing {path}")
    extra = {}
    for line in path.read_text().splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        code, action, repl = parts[0], parts[6], parts[7]
        if action != "map" or not repl:
            continue
        if code in OLD_REPLACEMENT or code in DELETE or code in HAND_REPLACEMENT:
            continue
        extra[code] = repl
    if len(extra) < 100:
        raise SystemExit(f"{path} has {len(extra)} mappings, expected the parent table")
    return extra


REPLACEMENT = {**OLD_REPLACEMENT, **HAND_REPLACEMENT, **load_parent_replacements()}
MAP_COLS = ["pdb_id", "auth_asym_id", "asym_id", "instance_id", "entity_id",
            "initial_release_date", "source_organism", "sequence_clean", "sequence_can",
            "embed_id", "masked_id", "polymer_type"]


def apply_codes(sequence, table, delete):
    def sub(match):
        code = match.group(1)
        if code in delete:
            return ""
        return table.get(code, match.group(0))
    return PAREN.sub(sub, sequence)


def normalize(seq):
    return (seq or "").upper().replace(" ", "").replace("\n", "").replace(";", "")


def classify(seq, table, delete):
    text = apply_codes(normalize(seq), table, delete)
    if not text:
        return None, "empty"
    if "(" in text or ")" in text:
        return None, "paren"
    if any(ch not in ALLOWED for ch in text):
        return None, "symbol"
    return text, "ok"


def read_fasta(path):
    seq_to_id, id_to_seq, order = {}, {}, []
    name, chunks = None, []

    def push():
        if name is None:
            return
        seq = "".join(chunks)
        if name in id_to_seq or seq in seq_to_id:
            raise SystemExit(f"duplicate fasta entry in {path}: {name}")
        seq_to_id[seq] = name
        id_to_seq[name] = seq
        order.append(name)

    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                push()
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        push()
    return seq_to_id, id_to_seq, order


def write_fasta(path, pairs):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        for sid, seq in pairs:
            fh.write(f">{sid}\n{seq}\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parts(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(("\n".join(rows) + "\n") if rows else "")
    os.replace(tmp, path)


def read_optional_fasta(path):
    if path.exists() and path.stat().st_size:
        return read_fasta(path)
    return {}, {}, []


def append_slice(path, start, end, step=80000):
    """Add new part rows after the ranges already listed. Existing rows stay."""
    rows = []
    if path.exists():
        rows = [line for line in path.read_text().splitlines() if line.strip()]
    if end <= start:
        return
    used = {line.split("\t")[0] for line in rows}
    ranges = {(int(line.split("\t")[2]), int(line.split("\t")[3])) for line in rows}
    prefix = "pdb_rec_long" if path.name.startswith("pdb_recovered_long") else "pdb_rec_s"
    i = 0
    cursor = start
    changed = False
    while cursor < end:
        nxt = min(end, cursor + step)
        if (cursor, nxt) not in ranges:
            while f"{prefix}{i}" in used:
                i += 1
            name = f"{prefix}{i}"
            used.add(name)
            rows.append(f"{name}\t{name}\t{cursor}\t{nxt}")
            changed = True
            i += 1
        cursor = nxt
    if changed:
        write_parts(path, rows)


def part_rows(prefix, out_prefix, n, step):
    rows = []
    i = 0
    for start in range(0, n, step):
        end = min(n, start + step)
        rows.append(f"{prefix}{i}\t{out_prefix}{i}\t{start}\t{end}")
        i += 1
    return rows


def write_template_fate(queries_path, frame, dest):
    """Count stored AF template labels against the cleaned protein chains."""
    import json
    import pyarrow.parquet as pq

    info = {}
    pdb_auths = {}
    for pdb, auth, state, seq, raw in zip(
            frame.pdb_id.tolist(), frame.auth_asym_id.tolist(), frame.clean_status.tolist(),
            frame.sequence_clean.tolist(), frame.sequence.tolist()):
        key = f"{str(pdb).upper()}_{auth}"
        codes = []
        if state == "paren":
            codes = PAREN.findall(apply_codes(normalize(raw), REPLACEMENT, DELETE))
        length = len(seq) if isinstance(seq, str) else 0
        info[key] = (state, codes, length)
        pdb_auths.setdefault(str(pdb).upper(), set()).add(str(auth))

    def labels_of(raw):
        if isinstance(raw, str):
            return json.loads(raw) if raw else []
        return list(raw or [])

    table = pq.read_table(queries_path, columns=["db_accession", "template_chains"])
    counts = {}
    examples = {}
    code_counts = {}

    def add(bucket, acc, label, detail):
        counts[bucket] = counts.get(bucket, 0) + 1
        rows = examples.setdefault(bucket, [])
        if len(rows) < 8:
            rows.append((acc, str(label), detail))

    for acc, raw in zip(table.column("db_accession").to_pylist(),
                        table.column("template_chains").to_pylist()):
        for label in labels_of(raw):
            text = str(label).strip()
            if "_" not in text or text.endswith("_?"):
                add("bad_label", acc, text, "")
                continue
            pdb, auth = text.rsplit("_", 1)
            key = f"{pdb.upper()}_{auth}"
            hit = info.get(key)
            if hit is None:
                if pdb.upper() in pdb_auths:
                    have = ",".join(sorted(pdb_auths[pdb.upper()])[:8])
                    add("chain_id_not_in_entry", acc, text, have)
                else:
                    add("no_protein_polymer", acc, text, "")
                continue
            state, codes, length = hit
            if state == "ok" and length > 1022:
                add("mapped_longer_than_1022", acc, text, str(length))
            elif state == "ok":
                add("mapped", acc, text, str(length))
            elif state == "paren":
                for code in codes:
                    code_counts[code] = code_counts.get(code, 0) + 1
                add("still_parentheses", acc, text, ",".join(codes[:6]))
            else:
                add(state or "unclassified", acc, text, "")
    lines = ["count\tbucket"]
    for name, n in sorted(counts.items(), key=lambda item: -item[1]):
        lines.append(f"{n}\t{name}")
    lines.append("code\tstill_parentheses_labels")
    for code, n in sorted(code_counts.items(), key=lambda item: -item[1])[:40]:
        lines.append(f"{code}\t{n}")
    lines.append("examples")
    for name, rows in examples.items():
        if name == "mapped":
            continue
        for acc, label, detail in rows:
            lines.append(f"{name}\t{acc}\t{label}\t{detail}")
    Path(dest).write_text("\n".join(lines) + "\n")
    print(f"template fate {dest}", flush=True)
    for name, n in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"fate {name} {n:,}", flush=True)


def recover(parts, outdir, parts_dir, queries=None):
    out = Path(outdir)
    short_path = out / "pdb_short.fasta"
    long_path = out / "pdb_long.fasta"
    map_path = out / "pdb_chain_map.parquet"
    for path in (short_path, long_path, map_path):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    short_sha, long_sha = sha256(short_path), sha256(long_path)
    short_s2i, short_i2s, _ = read_fasta(short_path)
    long_s2i, long_i2s, _ = read_fasta(long_path)
    rec_short_s2i, rec_short_i2s, rec_short_order = read_optional_fasta(out / "pdb_recovered_short.fasta")
    rec_long_s2i, rec_long_i2s, rec_long_order = read_optional_fasta(out / "pdb_recovered_long.fasta")
    seq_maps = [short_s2i, long_s2i, rec_short_s2i, rec_long_s2i]
    id_maps = [short_i2s, long_i2s, rec_short_i2s, rec_long_i2s]
    for i, left_seq in enumerate(seq_maps):
        for right_seq, right_ids in zip(seq_maps[i + 1:], id_maps[i + 1:]):
            if set(left_seq) & set(right_seq) or set(id_maps[i]) & set(right_ids):
                raise SystemExit("FASTA files share a sequence or id")
    known = {**short_s2i, **long_s2i, **rec_short_s2i, **rec_long_s2i}
    id_to_seq = {**short_i2s, **long_i2s, **rec_short_i2s, **rec_long_i2s}
    for sid in id_to_seq:
        if not (sid.startswith("p") and sid[1:].isdigit()):
            raise SystemExit(f"unexpected embed id {sid}")
    next_n = max(int(sid[1:]) for sid in id_to_seq) + 1

    old = pd.read_parquet(map_path)
    if list(old.embed_id) != list(old.masked_id):
        raise SystemExit("existing chain map embed_id and masked_id differ")
    old_ids = set(old.embed_id)
    if old_ids != set(id_to_seq):
        raise SystemExit(
            f"chain map ids {len(old_ids):,} != fasta ids {len(id_to_seq):,}")
    bad = 0
    for sid, seq in zip(old.embed_id.tolist(), old.sequence_clean.tolist()):
        if id_to_seq.get(sid) != seq:
            bad += 1
    if bad:
        raise SystemExit(f"{bad:,} chain-map sequences disagree with the FASTA")
    old_by_inst = {
        str(inst): (sid, seq)
        for inst, sid, seq in zip(old.instance_id.astype(str), old.embed_id, old.sequence_clean)
    }

    frames = [load_chains(p) for p in parts]
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("instance_id", keep="last")
    n0 = len(df)
    if "polymer_type" not in df.columns:
        raise SystemExit("chain table has no polymer_type")
    df = df[df.polymer_type == "Protein"].copy()
    n_protein = len(df)

    cleaned, status, old_status = [], [], []
    leftover = {}
    for seq in df.sequence.tolist():
        new_text, new_state = classify(seq, REPLACEMENT, DELETE)
        _, old_state = classify(seq, OLD_REPLACEMENT, set())
        cleaned.append(new_text)
        status.append(new_state)
        old_status.append(old_state)
        if new_state == "paren":
            for code in PAREN.findall(apply_codes(normalize(seq), REPLACEMENT, DELETE)):
                leftover[code] = leftover.get(code, 0) + 1
    old_paren = old_status.count("paren")
    if old_paren != 37688:
        raise SystemExit(f"old parenthesis count is {old_paren:,}, expected 37,688")

    df["sequence_clean"] = cleaned
    df["clean_status"] = status
    keep = df[df.sequence_clean.notna()].copy()
    ids = []
    new_short, new_long = [], []
    assigned = dict(known)
    for seq in keep.sequence_clean.tolist():
        sid = assigned.get(seq)
        if sid is None:
            sid = f"p{next_n:07d}"
            next_n += 1
            assigned[seq] = sid
            if len(seq) > 1022:
                new_long.append((sid, seq))
            else:
                new_short.append((sid, seq))
        ids.append(sid)
    keep["embed_id"] = ids
    keep["masked_id"] = ids

    new_by_inst = {
        str(inst): (sid, seq)
        for inst, sid, seq in zip(
            keep.instance_id.astype(str), keep.embed_id, keep.sequence_clean)
    }
    missing = [inst for inst in old_by_inst if inst not in new_by_inst]
    changed = [inst for inst in old_by_inst if inst in new_by_inst and new_by_inst[inst] != old_by_inst[inst]]
    if missing or changed:
        raise SystemExit(
            f"refusing to write: {len(missing):,} existing chains missing, {len(changed):,} ids changed")
    new_id_set = {sid for sid, _ in new_short + new_long}
    if new_id_set & old_ids:
        raise SystemExit("new embed id collides with an existing id")

    for col in MAP_COLS:
        if col not in keep.columns:
            keep[col] = None
    bak = out / "pdb_chain_map.before_recover.parquet"
    if not bak.exists():
        import shutil
        shutil.copy2(map_path, bak)
    write_fasta(
        out / "pdb_recovered_short.fasta",
        [(sid, rec_short_i2s[sid]) for sid in rec_short_order] + new_short)
    write_fasta(
        out / "pdb_recovered_long.fasta",
        [(sid, rec_long_i2s[sid]) for sid in rec_long_order] + new_long)
    tmp_map = out / ".pdb_chain_map.recover.parquet"
    keep[MAP_COLS].to_parquet(tmp_map, index=False)
    os.replace(tmp_map, map_path)
    if sha256(short_path) != short_sha or sha256(long_path) != long_sha:
        raise SystemExit("original FASTA changed while recovering")

    parts_dir = Path(parts_dir)
    append_slice(parts_dir / "pdb_recovered_short_parts.tsv",
                 len(rec_short_order), len(rec_short_order) + len(new_short))
    append_slice(parts_dir / "pdb_recovered_long_parts.tsv",
                 len(rec_long_order), len(rec_long_order) + len(new_long))

    previously_dropped = [i for i, state in enumerate(old_status) if state == "paren"]
    recovered_chains = sum(1 for i in previously_dropped if status[i] == "ok")
    reused = sum(
        1 for i in previously_dropped
        if status[i] == "ok" and cleaned[i] in known)
    counts = {
        "rows_in": n0,
        "protein_rows": n_protein,
        "old_paren": old_paren,
        "recovered_chains": recovered_chains,
        "recovered_reused_existing_sequence": reused,
        "recovered_new_chains": recovered_chains - reused,
        "still_paren": status.count("paren"),
        "drop_empty": status.count("empty"),
        "drop_symbol": status.count("symbol"),
        "new_unique_short": len(new_short),
        "new_unique_long": len(new_long),
        "kept_rows": len(keep),
        "unique": len(assigned),
    }
    (out / "recover_counts.txt").write_text(
        "".join(f"{k}\t{v}\n" for k, v in counts.items()))
    pending = out / "recover.pending"
    if pending.exists():
        pending.unlink()
    print(" ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)
    top = sorted(leftover.items(), key=lambda item: item[1], reverse=True)[:12]
    print("still_paren_codes " + " ".join(f"{code}:{n}" for code, n in top), flush=True)
    # Examples are chains the old map excluded.
    shown = 0
    old_inst = set(old_by_inst)
    for inst, pdb, auth, raw, text, sid in zip(
            keep.instance_id.astype(str), keep.pdb_id, keep.auth_asym_id,
            keep.sequence, keep.sequence_clean, keep.embed_id):
        if inst in old_inst:
            continue
        kind = "reused" if text in known else "new"
        print(f"example {pdb}_{auth} {kind} {sid} {text[:60]}", flush=True)
        shown += 1
        if shown >= 8:
            break
    if queries:
        write_template_fate(queries, df, out / "template_label_fate.txt")
    print("RECOVER_DONE", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", action="append", required=True, help="fetch directory or chains.jsonl")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--recover", action="store_true",
                    help="keep existing FASTA ids and write only newly encodable sequences")
    ap.add_argument("--parts-dir", default=".", help="where recovered part tables are written")
    ap.add_argument("--queries", default="", help="AF query parquet for the template-label report")
    args = ap.parse_args()
    if args.recover:
        recover(args.parts, args.outdir, args.parts_dir, args.queries or None)
        return
    out = Path(args.outdir)
    if (out / "pdb_short.fasta").exists() or (out / "pdb_long.fasta").exists():
        raise SystemExit("FASTA already exists; use --recover so existing embed ids stay put")
    out.mkdir(parents=True, exist_ok=True)
    frames = [load_chains(p) for p in args.parts]
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("instance_id", keep="last")
    n0 = len(df)
    if "polymer_type" not in df.columns:
        raise SystemExit("chain table has no polymer_type")
    df = df[df.polymer_type == "Protein"].copy()
    n_protein = len(df)

    cleaned, status = [], []
    for seq in df.sequence.tolist():
        text, state = classify(seq, REPLACEMENT, DELETE)
        cleaned.append(text)
        status.append(state)
    df["sequence_clean"] = cleaned
    df["clean_status"] = status
    keep = df[df.sequence_clean.notna()].copy()
    uniq = {}
    ids = []
    for seq in keep.sequence_clean.tolist():
        if seq not in uniq:
            uniq[seq] = f"p{len(uniq):07d}"
        ids.append(uniq[seq])
    keep["embed_id"] = ids
    keep["masked_id"] = ids
    short, long = [], []
    for seq, sid in uniq.items():
        if len(seq) > 1022:
            long.append((sid, seq))
        else:
            short.append((sid, seq))
    write_fasta(out / "pdb_short.fasta", short)
    write_fasta(out / "pdb_long.fasta", long)
    for col in MAP_COLS:
        if col not in keep.columns:
            keep[col] = None
    keep[MAP_COLS].to_parquet(out / "pdb_chain_map.parquet", index=False)
    counts = {
        "rows_in": n0,
        "protein_rows": n_protein,
        "kept_rows": len(keep),
        "unique": len(uniq),
        "unique_short": len(short),
        "unique_long": len(long),
        "drop_empty": status.count("empty"),
        "drop_paren": status.count("paren"),
        "drop_symbol": status.count("symbol"),
        "nonprotein": n0 - n_protein,
    }
    (out / "fasta_counts.txt").write_text(
        "".join(f"{k}\t{v}\n" for k, v in counts.items()))
    print(" ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)


if __name__ == "__main__":
    main()
