#!/usr/bin/env python3
"""Prepare GenEra inputs for the 3800 selection on the analysis server."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/path/to/server_data/genEra/sel3800")
FASTA = ROOT / "selected.fasta"
META = ROOT / "selected_with_taxonomy.tsv"
SEQS = ROOT / "selected_sequences.tsv"
NAMES = Path("/path/to/server_data/genEra/taxdump/names.dmp")
CHUNK = 50

# Prefer these exact taxids for the four dominant UniProt proteomes.
FORCE_TAXID = {
    "Arabidopsis thaliana": 3702,
    "Glycine max": 3847,
    "Oryza sativa subsp. japonica": 39947,
    "Oryza sativa subsp. indica": 39946,
    "Zea mays": 4577,
}


def load_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    header = None
    buf: list[str] = []
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    seqs[header] = "".join(buf)
                # headers may be accession or AF-ACC-F1
                raw = line[1:].strip().split()[0]
                m = re.match(r"AF-(.+)-F\d+$", raw)
                header = m.group(1) if m else raw
                buf = []
            else:
                buf.append(line.strip())
    if header is not None:
        seqs[header] = "".join(buf)
    return seqs


def load_names(path: Path) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    """Return (sci_or_synonym -> taxids, genus scientific -> taxids)."""
    out: Dict[str, List[int]] = defaultdict(list)
    genus: Dict[str, List[int]] = defaultdict(list)
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 4:
                continue
            taxid = int(parts[0])
            name = parts[1]
            ntype = parts[3]
            if ntype in ("scientific name", "synonym", "equivalent name", "includes"):
                if taxid not in out[name]:
                    out[name].append(taxid)
            if ntype == "scientific name" and " " not in name:
                if taxid not in genus[name]:
                    genus[name].append(taxid)
    return out, genus


def _unique(cands: List[int]) -> Optional[int]:
    uniq = sorted(set(cands))
    if len(uniq) == 1:
        return uniq[0]
    return None


def resolve_taxid(
    organism: str, names: Dict[str, List[int]], genus: Dict[str, List[int]]
) -> int:
    if organism in FORCE_TAXID:
        return FORCE_TAXID[organism]
    hit = _unique(names.get(organism, []))
    if hit is not None:
        return hit
    base = re.sub(r" subsp\..*$", "", organism).strip()
    hit = _unique(names.get(base, []))
    if hit is not None:
        return hit
    # Genus-only fallback for rare orphans (e.g. missing species epithet).
    g = organism.split()[0]
    hit = _unique(genus.get(g, []))
    if hit is not None:
        return hit
    raise KeyError(
        f"cannot resolve taxid for {organism!r} "
        f"name_cands={names.get(organism, [])} genus_cands={genus.get(g, [])}"
    )


def species_key(organism: str, taxid: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", organism).strip("_")
    return f"{slug}_{taxid}"


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "query").mkdir(exist_ok=True)
    (ROOT / "chunks").mkdir(exist_ok=True)
    (ROOT / "hits").mkdir(exist_ok=True)
    (ROOT / "out").mkdir(exist_ok=True)
    (ROOT / "tmp").mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)

    raw = load_fasta(FASTA)
    print(f"fasta_sequences {len(raw)}", flush=True)

    # FASTA headers are AFDB seq_ids (a0...); map to UniProt accessions.
    import csv

    rows = []  # (accession, organism, seq_id)
    if META.exists():
        with META.open(newline="") as handle:
            for r in csv.DictReader(handle, delimiter="\t"):
                rows.append(
                    (
                        str(r["representative_accession"]),
                        str(r["organism"]),
                        str(r["seq_id"]),
                    )
                )
    else:
        with SEQS.open(newline="") as handle:
            for r in csv.DictReader(handle, delimiter="\t"):
                rows.append(
                    (
                        str(r["representative_accession"]),
                        str(r["organism_scientific"]),
                        str(r["seq_id"]),
                    )
                )

    seqs: dict[str, str] = {}
    missing_seq = []
    for acc, org, seq_id in rows:
        if seq_id in raw:
            seqs[acc] = raw[seq_id]
        elif acc in raw:
            seqs[acc] = raw[acc]
        else:
            missing_seq.append(f"{acc}\t{seq_id}")

    names, genus = load_names(NAMES)
    species_acc: dict[str, dict] = {}
    id_rows = ["chunk\tspecies\ttaxid\tdb_accession\torganism"]

    for acc, org, _seq_id in rows:
        if acc not in seqs:
            continue
        taxid = resolve_taxid(org, names, genus)
        key = species_key(org, taxid)
        info = species_acc.setdefault(key, {"taxid": taxid, "organism": org, "acc": []})
        info["acc"].append(acc)

    if missing_seq:
        (ROOT / "missing_sequences.txt").write_text("\n".join(missing_seq) + "\n")
        print(f"MISSING_SEQUENCES {len(missing_seq)}", flush=True)
        raise SystemExit(1)

    # write per-species query FASTAs + taxid files
    all_acc_order = []
    for key, info in sorted(species_acc.items(), key=lambda kv: -len(kv[1]["acc"])):
        fa = ROOT / "query" / f"{key}.fa"
        with fa.open("w") as handle:
            for acc in info["acc"]:
                handle.write(f">{acc}\n{seqs[acc]}\n")
                all_acc_order.append((key, info["taxid"], acc, info["organism"]))
        (ROOT / "query" / f"{key}.taxid").write_text(f"{info['taxid']}\n")
        print(f"species {key} n={len(info['acc'])} taxid={info['taxid']}", flush=True)

    # diamond chunks of CHUNK proteins (order largest-species-first for early progress)
    chunks_dir = ROOT / "chunks"
    for old in chunks_dir.glob("chunk_*.fa"):
        old.unlink()
    chunk_i = -1
    for i, (key, taxid, acc, org) in enumerate(all_acc_order):
        if i % CHUNK == 0:
            chunk_i += 1
            out = (chunks_dir / f"chunk_{chunk_i:02d}.fa").open("w")
        out.write(f">{acc}\n{seqs[acc]}\n")
        id_rows.append(f"{chunk_i:02d}\t{key}\t{taxid}\t{acc}\t{org}")
        if (i + 1) % CHUNK == 0 or i + 1 == len(all_acc_order):
            out.close()

    (ROOT / "species_ids.tsv").write_text("\n".join(id_rows) + "\n")
    (ROOT / "species.tsv").write_text(
        "species\ttaxid\torganism\tn\n"
        + "".join(
            f"{k}\t{v['taxid']}\t{v['organism']}\t{len(v['acc'])}\n"
            for k, v in sorted(species_acc.items(), key=lambda kv: -len(kv[1]["acc"]))
        )
    )
    print(
        f"PREP_DONE sequences={len(all_acc_order)} species={len(species_acc)} "
        f"chunks={chunk_i + 1}",
        flush=True,
    )


if __name__ == "__main__":
    main()
