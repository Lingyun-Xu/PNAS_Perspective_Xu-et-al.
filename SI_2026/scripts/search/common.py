"""Shared paths and helpers for the PDB-only and PDB-minus-pdb3825 search variants."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
CAMP = ROOT / "campaign"
BIN = CAMP / "tools" / "bin"
VARIANTS = ("pdbonly", "minus3825")
PDB3825 = ROOT / "distances" / "plant_library" / "excluded_embed_ids.txt"


def check_variant(variant):
    if variant not in VARIANTS:
        raise SystemExit(f"variant must be one of {VARIANTS}, got {variant!r}")
    return variant


def pdb3825_ids():
    ids = set(PDB3825.read_text().split())
    if len(ids) != 3825:
        raise SystemExit(f"expected 3825 recent plant sequences, found {len(ids)}")
    return ids


def chain_map():
    """(PDB id upper, auth chain) -> embed_id, and PDB id -> embed ids of its protein chains."""
    ch = pd.read_parquet(ROOT / "pdb_fasta/pdb_chain_map.parquet",
                         columns=["pdb_id", "auth_asym_id", "embed_id", "polymer_type"])
    ch = ch[ch.embed_id.notna()].copy()
    ch["pdb_id"] = ch.pdb_id.astype(str).str.upper()
    ch["auth_asym_id"] = ch.auth_asym_id.astype(str)
    ch["embed_id"] = ch.embed_id.astype(str)
    by_chain = dict(zip(zip(ch.pdb_id, ch.auth_asym_id), ch.embed_id))
    by_entry = ch.groupby("pdb_id").embed_id.apply(lambda s: sorted(set(s))).to_dict()
    return by_chain, by_entry


NAME_RE = re.compile(r"^([0-9A-Za-z]{4})\.cif(?:\.gz)?(?:_(.+))?$")


def foldseek_embed_ids(name, by_chain, by_entry):
    """Embed ids behind a Foldseek PDB target name ('5amw.cif_B' or single-chain '101m.cif')."""
    m = NAME_RE.match(str(name))
    if not m:
        return []
    pdb, chain = m.group(1).upper(), m.group(2)
    if chain is not None:
        eid = by_chain.get((pdb, chain))
        return [eid] if eid else []
    return list(by_entry.get(pdb, []))
