"""Add NCBI-taxonomy-based group labels to the v6 parquets (47 proteomes and Swiss-Prot).

New columns (existing columns, including `superkingdom`, are left untouched):
  tax_domain   Bacteria / Archaea / Eukaryota / Viruses / Other
  tax_group6   Archaea, Bacteria, Protist, Fungi, Animalia, Viridiplantae (+ Viruses / Other),
               the 6-group scheme of AF2_unique_species_find_what_they_are_shortenedagain_082524.csv
  tax_group7   as tax_group6 but parasitic worms split from Animalia ("Parasitic Worms"), the scheme of
               "p_values_matrix of pLDDT.csv"; only defined for the 47 proteomes (null for Swiss-Prot)
  tax_group_fine   as tax_group6 but Animalia split into Vertebrata, Arthropoda, Nematoda, Platyhelminthes,
               Other Metazoa
  tax_phylum, tax_class, tax_kingdom   NCBI rank names from the lineage, for finer splits later
"Protist" = any eukaryote outside Viridiplantae, Fungi and Metazoa (a paraphyletic convenience group).
Taxids that NCBI has deleted (delnodes.dmp) but UniProt still carries are resolved via the genus name.

Usage: python add_taxonomy.py
"""
import tarfile
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BASE = Path("/path/to/server_data/afdb_v6")
TAX = BASE / "taxonomy"
DUMP = TAX / "taxdump.tar.gz"
URL = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz"
FILES = [BASE / "AF2_48_proteomes_v6.parquet", BASE / "AF2_swissprot_v6.parquet"]

DOMAINS = {2: "Bacteria", 2157: "Archaea", 2759: "Eukaryota", 10239: "Viruses"}
EUK_GROUPS = {33090: "Viridiplantae", 4751: "Fungi", 33208: "Animalia"}
METAZOA_FINE = {7742: "Vertebrata", 6656: "Arthropoda", 6231: "Nematoda", 6157: "Platyhelminthes"}
LABELS = ("tax_domain", "tax_group6", "tax_group_fine", "tax_kingdom", "tax_phylum", "tax_class")
PARASITIC_WORM_PROTEOMES = ("ONCVO", "TRITR", "STRER", "BRUMA", "WUCBA", "DRAME", "SCHMA")


def load_taxonomy():
    TAX.mkdir(exist_ok=True)
    if not DUMP.exists():
        urllib.request.urlretrieve(URL, DUMP)
    parent, rank, name, merged, genus = {}, {}, {}, {}, {}
    with tarfile.open(DUMP) as tf:
        for line in tf.extractfile("nodes.dmp").read().decode().splitlines():
            f = line.split("\t|\t")
            t = int(f[0])
            parent[t], rank[t] = int(f[1]), f[2]
        for line in tf.extractfile("names.dmp").read().decode().splitlines():
            f = line.split("\t|\t")
            if f[3].startswith("scientific name"):
                name[int(f[0])] = f[1]
        for line in tf.extractfile("merged.dmp").read().decode().splitlines():
            f = line.split("\t|\t")
            merged[int(f[0])] = int(f[1].split("\t")[0])
    for t, n in name.items():
        if rank.get(t) == "genus":
            genus.setdefault(n, t)
    return parent, rank, name, merged, genus


def classify(taxid, organism, tax, cache):
    if taxid in cache:
        return cache[taxid]
    parent, rank, name, merged, genus = tax
    t = merged.get(taxid, taxid)
    if t not in parent and organism:
        t = genus.get(organism.split()[0], t)
    out = dict.fromkeys(LABELS)
    out.update(tax_domain="Other", tax_group6="Other", tax_group_fine="Other")
    if t not in parent:
        cache[taxid] = out
        return out
    lineage = []
    while True:
        lineage.append(t)
        if t == 1 or parent[t] == t:
            break
        t = parent[t]
    ids = set(lineage)
    for tid, label in DOMAINS.items():
        if tid in ids:
            out["tax_domain"] = label
    if out["tax_domain"] == "Eukaryota":
        out["tax_group6"] = next((g for tid, g in EUK_GROUPS.items() if tid in ids), "Protist")
    elif out["tax_domain"] != "Other":
        out["tax_group6"] = out["tax_domain"]
    out["tax_group_fine"] = out["tax_group6"]
    if out["tax_group6"] == "Animalia":
        out["tax_group_fine"] = next((g for tid, g in METAZOA_FINE.items() if tid in ids), "Other Metazoa")
    for tid in lineage:
        r = rank.get(tid)
        if r in ("kingdom", "phylum", "class") and out[f"tax_{r}"] is None:
            out[f"tax_{r}"] = name.get(tid)
    cache[taxid] = out
    return out


def main():
    tax = load_taxonomy()
    cache = {}
    for path in FILES:
        table = pq.read_table(path)
        taxids = table.column("ncbi_taxonomy_id").to_pylist()
        organisms = table.column("organism_scientific").to_pylist()
        labels = [classify(t, o, tax, cache) if t is not None else dict.fromkeys(LABELS)
                  for t, o in zip(taxids, organisms)]
        new = {k: [lab[k] for lab in labels] for k in LABELS}
        if "proteome_tar" in table.column_names and "swissprot" not in path.name:
            tars = table.column("proteome_tar").to_pylist()
            new["tax_group7"] = ["Parasitic Worms" if any(f"_{w}_" in t for w in PARASITIC_WORM_PROTEOMES)
                                 else g for t, g in zip(tars, new["tax_group6"])]
        else:
            new["tax_group7"] = [None] * len(taxids)
        for k in [c for c in new if c in table.column_names]:
            table = table.drop([k])
        for k, v in new.items():
            table = table.append_column(k, pa.array(v, type=pa.string()))
        tmp = path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.rename(path)

        print(f"\n{path.name}: {table.num_rows:,} rows")
        counts = pc.value_counts(table.column("tax_group6")).to_pylist()
        print("  tax_group6:", {c["values"]: c["counts"] for c in sorted(counts, key=lambda c: -c["counts"])})
        cf = pc.value_counts(table.column("tax_group_fine")).to_pylist()
        print("  tax_group_fine:", {c["values"]: c["counts"] for c in sorted(cf, key=lambda c: -c["counts"])})
        if "swissprot" not in path.name:
            sk = [s.strip() if s else None for s in table.column("superkingdom").to_pylist()]
            mism = sorted({(s, g, o) for s, g, o in zip(sk, new["tax_group6"],
                                                         table.column("organism_scientific").to_pylist())
                           if s != g})
            print(f"  superkingdom (species CSV) vs tax_group6 disagreements: {len(mism)}")
            for m in mism:
                print("   ", m)
            c7 = pc.value_counts(table.column("tax_group7")).to_pylist()
            print("  tax_group7:", {c["values"]: c["counts"] for c in c7})


if __name__ == "__main__":
    main()
