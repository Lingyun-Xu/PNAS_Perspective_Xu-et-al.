#!/usr/bin/env python3
"""Foldseek target database of the baseline template pool plus the AFDB v6 models of sel3800.

  python set2_foldseek.py models   link the 3,554 models already in campaign/dr/structures, download the others
                                   (AFDB v6 PDB files, one at a time)
  python set2_foldseek.py db       createdb of the September 2026 mmCIF tree plus the 3,800 models (sel_AF-<acc>-F1),
                                   then createsubdb without the chains of pdb3825 sequences (as variants/foldseek_variant
                                   build_minus), then createindex
  python set2_foldseek.py search   easy-search of the plant queryDB with the options of the earlier searches
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
CAMP = ROOT / "campaign"
sys.path.insert(0, str(CAMP / "variants"))
from common import chain_map, foldseek_embed_ids, pdb3825_ids  # noqa: E402

FOLDSEEK = CAMP / "tools" / "bin" / "foldseek"
MMCIF = CAMP / "foldseek" / "pdb_mmcif"
QUERY = CAMP / "foldseek" / "queryDB"
FS = CAMP / "foldseek_set2"
MODELS = CAMP / "set2" / "structures"
OLD_MODELS = CAMP / "dr" / "structures"
SEL = CAMP / "counterfactual" / "cf_sel3800_selected.tsv"
UA = "Mozilla/5.0 (compatible; research; +https://alphafold.ebi.ac.uk)"


def run(cmd):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True)


def accessions():
    sel = pd.read_csv(SEL, sep="\t", dtype={"representative_accession": str})
    accs = sel.representative_accession.astype(str).tolist()
    if len(set(accs)) != 3800:
        raise SystemExit(f"expected 3800 representative accessions, found {len(set(accs))}")
    return accs


def download(acc):
    dest = MODELS / f"AF-{acc}-F1.pdb"
    url = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.pdb"
    partial = dest.with_suffix(".pdb.partial")
    for attempt in range(12):
        proc = subprocess.run(["curl", "-L", "-A", UA, "--max-time", "60", "-o", str(partial), "-w", "%{http_code}",
                               url], capture_output=True, text=True)
        code = (proc.stdout or "").strip()
        size = partial.stat().st_size if partial.exists() else 0
        body = partial.read_bytes()[:80] if partial.exists() else b""
        if code == "200" and size > 1000 and not body.startswith((b"<", b"<?")):
            partial.replace(dest)
            time.sleep(1.0)
            return True
        if partial.exists():
            partial.unlink()
        wait = [180, 300, 600][min(attempt, 2)] if code == "429" else 5 + attempt
        print(f"http {code or 'none'} {acc}; wait {wait}s", flush=True)
        time.sleep(wait)
    return False


def models():
    MODELS.mkdir(parents=True, exist_ok=True)
    linked = fetched = 0
    todo = []
    for acc in accessions():
        dest = MODELS / f"AF-{acc}-F1.pdb"
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        old = OLD_MODELS / f"AF-{acc}-F1.pdb"
        if old.exists() and old.stat().st_size > 1000:
            dest.symlink_to(old.resolve())
            linked += 1
        else:
            todo.append(acc)
    print(f"linked {linked:,} from dr/structures; to download {len(todo):,}", flush=True)
    for k, acc in enumerate(todo, start=1):
        fetched += int(download(acc))
        if k % 25 == 0 or k == len(todo):
            print(f"downloaded {fetched:,} of {k:,}", flush=True)
    have = sum((MODELS / f"AF-{a}-F1.pdb").exists() for a in accessions())
    print(f"MODELS_DONE {have} of 3800", flush=True)
    if have < 3800:
        raise SystemExit("some models are missing")
    (FS / "MODELS_DONE").parent.mkdir(parents=True, exist_ok=True)
    (FS / "MODELS_DONE").write_text(f"{have}\n")


def db():
    if (FS / "TARGET_DB_DONE").exists():
        print("target db already built", flush=True)
        return
    if not (FS / "MODELS_DONE").exists():
        raise SystemExit("models are not ready")
    free = shutil.disk_usage(str(CAMP)).free / 1e9
    print(f"free disk {free:.0f} GB", flush=True)
    if free < 15:
        raise SystemExit("less than 15 GB free; not building")
    raw, full = FS / "target_raw", FS / "full"
    for path in (raw, full):
        if path.exists():
            shutil.rmtree(path)
    raw.mkdir(parents=True)
    full.mkdir(parents=True)
    cif = sorted(MMCIF.glob("*.cif.gz"))
    if len(cif) < 250000:
        raise SystemExit(f"only {len(cif)} mmCIF files")
    for path in cif:
        (raw / path.name).symlink_to(path.resolve())
    for acc in accessions():
        (raw / f"sel_AF-{acc}-F1.pdb").symlink_to((MODELS / f"AF-{acc}-F1.pdb").resolve())
    run([str(FOLDSEEK), "createdb", str(raw), str(full / "targetDB"), "--threads", "8"])
    recent = pdb3825_ids()
    by_chain, by_entry = chain_map()
    keep, lookup, dropped, unmapped, n_sel = [], [], 0, 0, 0
    for line in (full / "targetDB.lookup").read_text().splitlines():
        key, name = line.split("\t")[:2]
        if name.startswith("sel_"):
            n_sel += 1
        else:
            eids = foldseek_embed_ids(name, by_chain, by_entry)
            if not eids:
                unmapped += 1
            if any(e in recent for e in eids):
                dropped += 1
                continue
        keep.append(key)
        lookup.append(line)
    (FS / "keep_keys.txt").write_text("\n".join(keep) + "\n")
    print(f"target chains kept {len(keep):,} (selected models {n_sel:,}) dropped_pdb3825 {dropped:,} "
          f"unmapped_kept {unmapped:,}", flush=True)
    if not 9000 <= dropped <= 20000 or n_sel < 3790:
        raise SystemExit(f"unexpected composition: dropped {dropped}, selected {n_sel}")
    for suffix in ("", "_ss", "_ca", "_h"):
        run([str(FOLDSEEK), "createsubdb", str(FS / "keep_keys.txt"), str(full / f"targetDB{suffix}"),
             str(FS / f"targetDB{suffix}"), "--subdb-mode", "0"])
    (FS / "targetDB.lookup").write_text("\n".join(lookup) + "\n")
    with (FS / "target_labels.tsv").open("w") as handle:
        handle.write("name\thas_selected\n")
        for line in lookup:
            name = line.split("\t")[1]
            handle.write(f"{name}\t{int(name.startswith('sel_'))}\n")
    shutil.rmtree(full, ignore_errors=True)
    shutil.rmtree(raw, ignore_errors=True)
    tmp = FS / "tmp_createindex"
    tmp.mkdir(exist_ok=True)
    run([str(FOLDSEEK), "createindex", str(FS / "targetDB"), str(tmp), "--threads", "8"])
    shutil.rmtree(tmp, ignore_errors=True)
    n = sum(1 for _ in (FS / "targetDB.index").open())
    (FS / "TARGET_DB_DONE").write_text(f"chains {n}\n")
    print(f"TARGET_DB_DONE chains {n:,}", flush=True)


def search():
    out = FS / "search" / "plant_vs_set2"
    if (FS / "FOLDSEEK_SEARCH_DONE").exists():
        print("search already done", flush=True)
        return
    if not (FS / "TARGET_DB_DONE").exists():
        raise SystemExit("target DB missing")
    tmp = Path(os.environ.get("FS_TMP", str(FS / "search" / "tmp")))   # node-local disk when FS_TMP is set
    shutil.rmtree(FS / "search" / "tmp", ignore_errors=True)           # never resume from a partial earlier attempt
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    run([str(FOLDSEEK), "easy-search", str(QUERY), str(FS / "targetDB"), str(out), str(tmp),
         "--threads", os.environ.get("NSLOTS", "8"), "-e", "0.001", "--max-seqs", "20",
         "--format-output", "query,target,fident,alnlen,evalue,bits,qcov,tcov"])
    shutil.rmtree(tmp, ignore_errors=True)
    (FS / "FOLDSEEK_SEARCH_DONE").write_text(f"{out}\n")
    print("FOLDSEEK_SEARCH_DONE", flush=True)


def extra():
    """The plant queryDB was built without the accessions of an earlier selection. Those that are not in sel3800 are
    ordinary candidates: search their AFDB v6 models (campaign/dr/structures, the files used before) against the
    September 2026 PDB, the baseline and the baseline plus sel3800 targets with the same options."""
    if (FS / "EXTRA_DONE").exists():
        print("extra searches already done", flush=True)
        return
    if not (FS / "TARGET_DB_DONE").exists():
        raise SystemExit("target DB missing")
    old = pd.read_csv(CAMP / "selection_3800" / "selected_sequences.tsv", sep="\t", dtype=str)
    old = old.drop_duplicates("seq_id").representative_accession.astype(str)
    only_old = sorted(set(old) - set(accessions()))
    print(f"proteins of the earlier selection that are not in sel3800: {len(only_old)}", flush=True)
    raw = FS / "extra_raw"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    for acc in only_old:
        src = OLD_MODELS / f"AF-{acc}-F1.pdb"
        if not src.exists():
            raise SystemExit(f"model missing: {src}")
        (raw / f"AF-{acc}-F1.pdb").symlink_to(src.resolve())
    qdb = FS / "queryDB_extra"
    run([str(FOLDSEEK), "createdb", str(raw), str(qdb), "--threads", "8"])
    (FS / "search").mkdir(parents=True, exist_ok=True)
    for tag, target in (("pdbonly", CAMP / "foldseek_pdbonly" / "targetDB"),
                        ("minus3825", CAMP / "foldseek_minus3825" / "targetDB"),
                        ("set2", FS / "targetDB")):
        tmp = FS / "search" / f"tmp_extra_{tag}"
        tmp.mkdir(parents=True, exist_ok=True)
        run([str(FOLDSEEK), "easy-search", str(qdb), str(target), str(FS / "search" / f"extra_vs_{tag}"), str(tmp),
             "--threads", "8", "-e", "0.001", "--max-seqs", "20",
             "--format-output", "query,target,fident,alnlen,evalue,bits,qcov,tcov"])
        shutil.rmtree(tmp, ignore_errors=True)
    (FS / "EXTRA_DONE").write_text(f"{len(only_old)}\n")
    print("EXTRA_DONE", flush=True)


if __name__ == "__main__":
    {"models": models, "db": db, "search": search, "extra": extra}[sys.argv[1]]()
