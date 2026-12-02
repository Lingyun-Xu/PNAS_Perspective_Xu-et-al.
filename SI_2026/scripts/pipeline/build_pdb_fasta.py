#!/usr/bin/env python3
"""Clean sequences, apply <mask> at unobserved residues, write unique FASTA plus chain map.

beg_seq_id is a 1-based residue index. Parenthetical modified residues are replaced
first so the cleaned string is one character per residue. Sequences that still
contain parentheses are dropped. A chain whose every residue is unobserved is skipped.
"""
import json
import re
from pathlib import Path

import pandas as pd

REPLACEMENT = {
    "MSE": "M", "CME": "C", "MLY": "K", "SNN": "K", "SEP": "S", "TPO": "T", "LLP": "K",
    "UNK": "X", "OCS": "C", "KCR": "K", "CSO": "C", "PCA": "Q", "HYP": "P", "FME": "M",
    "CSD": "C", "M3L": "K", "M2L": "K", "MLZ": "K", "KCX": "K", "SME": "M",
}
PAREN = re.compile(r"\(([A-Za-z0-9]+)\)")


def replace_noncanonical(sequence):
    def sub(match):
        return REPLACEMENT.get(match.group(1), match.group(0))
    return PAREN.sub(sub, sequence)


def ranges_of(raw):
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return []
    spans = []
    for item in data or []:
        if isinstance(item, dict) and item.get("beg_seq_id") is not None:
            spans.append((int(item["beg_seq_id"]), int(item["end_seq_id"])))
    spans.sort()
    merged = []
    for b, e in spans:
        if e < b:
            continue
        if not merged or b > merged[-1][1] + 1:
            merged.append([b, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    return merged


def apply_mask(sequence, spans):
    """Insert <mask> per unobserved residue. Offset tracks the extra characters."""
    offset = 0
    for beg, end in spans:
        b = beg - 1 + offset
        e = end - 1 + offset
        if b < 0 or e >= len(sequence) or b > e:
            raise ValueError(f"range {beg}-{end} outside length {len(sequence)}")
        n = e - b + 1
        sequence = sequence[:b] + ("<mask>" * n) + sequence[e + 1:]
        offset += n * 5  # '<mask>' is 6 chars replacing 1
    return sequence


def load_chains(path):
    path = Path(path)
    jsonl = path / "chains.jsonl" if path.is_dir() else path
    if jsonl.suffix == ".jsonl" and jsonl.exists():
        rows = []
        bad = 0
        with jsonl.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
        if bad:
            print(f"skipped {bad} truncated jsonl lines")
        df = pd.DataFrame(rows)
    else:
        parts = sorted(path.glob("part_*.parquet")) if path.is_dir() else [path]
        if not parts:
            raise SystemExit(f"no chains in {path}")
        df = pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)
    if "instance_id" not in df.columns:
        raise SystemExit("chain table has no instance_id")
    df = df[df.instance_id.notna() & (df.instance_id.astype(str) != "") & (df.sequence.fillna("") != "")].copy()
    # A restarted id can appear twice. Keep the later, complete record.
    df = df.drop_duplicates("instance_id", keep="last")
    return df


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True, help="fetch directory (chains.jsonl) or a parquet")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_chains(args.parts)
    n0 = len(df)
    cleaned = []
    masked = []
    drop_paren = drop_range = drop_allmask = 0
    for seq, raw_u in zip(df.sequence.tolist(), df.unobserved_json.tolist()):
        seq = replace_noncanonical(seq or "")
        if "(" in seq or ")" in seq:
            cleaned.append(None)
            masked.append(None)
            drop_paren += 1
            continue
        spans = ranges_of(raw_u)
        try:
            m = apply_mask(seq, spans) if spans else seq
        except ValueError:
            cleaned.append(None)
            masked.append(None)
            drop_range += 1
            continue
        if m and set(m.split("<mask>")) <= {""}:
            cleaned.append(seq)
            masked.append(None)
            drop_allmask += 1
            continue
        cleaned.append(seq)
        masked.append(m)
    df["sequence_clean"] = cleaned
    df["sequence_masked"] = masked
    keep = df[df.sequence_masked.notna()].copy()
    uniq = {}
    ids = []
    for seq in keep.sequence_masked.tolist():
        if seq not in uniq:
            uniq[seq] = f"m{len(uniq):07d}"
        ids.append(uniq[seq])
    keep["masked_id"] = ids
    fasta = out / "pdb_masked_unique.fasta"
    with fasta.open("w") as fh:
        for seq, mid in uniq.items():
            fh.write(f">{mid}\n{seq}\n")
    cols = ["pdb_id", "auth_asym_id", "asym_id", "instance_id", "entity_id",
            "initial_release_date", "source_organism", "sequence_clean", "sequence_can",
            "sequence_masked", "masked_id"]
    keep[cols].to_parquet(out / "pdb_chain_map.parquet", index=False)
    print(f"rows_in {n0:,} kept {len(keep):,} unique_masked {len(uniq):,} "
          f"drop_paren {drop_paren:,} drop_range {drop_range:,} drop_all_unobserved {drop_allmask:,}")
    print(f"fasta {fasta}")


if __name__ == "__main__":
    main()
