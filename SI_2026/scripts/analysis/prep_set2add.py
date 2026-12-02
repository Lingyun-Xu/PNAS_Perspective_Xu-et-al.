#!/usr/bin/env python3
"""GenEra inputs on the analysis server for the revised sel3800 proteins that have no gene age yet.

Same taxid resolution as sel3800/prep_sel3800.py (FORCE_TAXID for the four proteomes, then names.dmp, then genus).
All queries go into one DIAMOND query file (chunks/mega_00.fa), so each nr volume is scanned once.
Inputs (ROOT): set2add.fasta (headers = representative accession) and set2add_sequences.tsv
(representative_accession, organism_scientific, seq_id).
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # a copy of sel3800/prep_sel3800.py sits here
from prep_sel3800 import load_names, resolve_taxid, species_key  # noqa: E402

ROOT = Path("/path/to/server_data/genEra/set2add")
NAMES = Path("/path/to/server_data/genEra/taxdump/names.dmp")


def load_fasta(path):
    seqs, header, buf = {}, None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                seqs[header] = "".join(buf)
            raw = line[1:].strip().split()[0]
            m = re.match(r"(?:sel_)?AF-(.+)-F\d+$", raw)
            header, buf = (m.group(1) if m else raw), []
        else:
            buf.append(line.strip())
    if header is not None:
        seqs[header] = "".join(buf)
    return seqs


def main():
    for d in ("query", "chunks", "hits", "out", "tmp", "logs"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    seqs = load_fasta(ROOT / "set2add.fasta")
    with (ROOT / "set2add_sequences.tsv").open(newline="") as handle:
        rows = [(r["representative_accession"], r["organism_scientific"]) for r in csv.DictReader(handle, delimiter="\t")]
    missing = [a for a, _ in rows if a not in seqs]
    if missing:
        raise SystemExit(f"missing sequences for {len(missing)}: {missing[:5]}")
    names, genus = load_names(NAMES)
    species = {}
    for acc, org in rows:
        taxid = resolve_taxid(org, names, genus)
        info = species.setdefault(species_key(org, taxid), {"taxid": taxid, "organism": org, "acc": []})
        info["acc"].append(acc)
    id_rows = ["chunk\tspecies\ttaxid\tdb_accession\torganism"]
    with (ROOT / "chunks" / "mega_00.fa").open("w") as mega:
        for key, info in sorted(species.items(), key=lambda kv: -len(kv[1]["acc"])):
            with (ROOT / "query" / f"{key}.fa").open("w") as fa:
                for acc in info["acc"]:
                    fa.write(f">{acc}\n{seqs[acc]}\n")
                    mega.write(f">{acc}\n{seqs[acc]}\n")
                    id_rows.append(f"00\t{key}\t{info['taxid']}\t{acc}\t{info['organism']}")
            (ROOT / "query" / f"{key}.taxid").write_text(f"{info['taxid']}\n")
            print(f"species {key} n={len(info['acc'])} taxid={info['taxid']}", flush=True)
    (ROOT / "species_ids.tsv").write_text("\n".join(id_rows) + "\n")
    (ROOT / "species.tsv").write_text("species\ttaxid\torganism\tn\n" + "".join(
        f"{k}\t{v['taxid']}\t{v['organism']}\t{len(v['acc'])}\n"
        for k, v in sorted(species.items(), key=lambda kv: -len(kv[1]["acc"]))))
    print(f"PREP_DONE sequences={len(rows)} species={len(species)} query_files=1", flush=True)


if __name__ == "__main__":
    main()
