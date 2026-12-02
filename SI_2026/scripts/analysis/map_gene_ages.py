#!/usr/bin/env python3
"""Map GenEra gene ages onto four conservation bins.

GenEra writes one row per gene: phylostratum name, numeric rank, and a
taxonomic-representativeness score. A row flagged as contamination, an
assignment error, or a score at or below 30 is not forced into a bin.
"""
import argparse
from pathlib import Path

import pandas as pd

RANKS_FINE = {"family", "genus", "species", "subspecies", "varietas", "forma", "strain"}
RANKS_ABOVE = {"domain", "superkingdom", "kingdom", "phylum", "class", "order", "subphylum",
               "subkingdom", "superclass", "superorder", "suborder", "infraclass",
               "cohort", "superphylum", "clade", "no rank"}
KINGDOMS = {33090: "Viridiplantae", 33208: "Metazoa", 4751: "Fungi"}
DOMAINS = {2: "Bacteria", 2157: "Archaea", 2759: "Eukaryota"}
FLAGGED = ("possible contamination", "error in phylostratum", "absent from the diamond")
META = Path("/path/to/server_data/conservation/query_meta.tsv")
NEFF = Path("/path/to/server_data/neff_v6/merged_neff.parquet")
DISORDER = Path("/path/to/server_data/disorder/results/merged_per_protein.parquet")
PFAM = Path("/path/to/server_data/disorder/inputs/pfam_domains_for_all_plants.csv")
OUT = Path("/path/to/server_data/genEra/gene_age_bins.parquet")
SUMMARY = Path("/path/to/server_data/genEra/gene_age_summary.txt")


def load_taxdump(path):
    import tarfile
    parent, rank, names = {}, {}, {}
    opener = tarfile.open(path) if str(path).endswith((".gz", ".tgz")) else None
    try:
        if opener is not None:
            nodes = opener.extractfile("nodes.dmp").read().decode().splitlines()
            name_lines = opener.extractfile("names.dmp").read().decode().splitlines()
        else:
            nodes = Path(path, "nodes.dmp").read_text().splitlines()
            name_lines = Path(path, "names.dmp").read_text().splitlines()
    finally:
        if opener is not None:
            opener.close()
    for line in nodes:
        fields = line.split("\t|\t")
        parent[int(fields[0])] = int(fields[1])
        rank[int(fields[0])] = fields[2]
    for line in name_lines:
        fields = [part.strip() for part in line.split("|")]
        if len(fields) < 4 or fields[3] != "scientific name":
            continue
        names.setdefault(fields[1].lower(), []).append(int(fields[0]))
    return parent, rank, names


def lineage(taxid, parent):
    out, seen, current = [], set(), taxid
    while current in parent and current not in seen:
        out.append(current)
        seen.add(current)
        if current == 1 or parent[current] == current:
            break
        current = parent[current]
    return out


def domain_of(ids):
    for taxid in DOMAINS:
        if taxid in ids:
            return taxid
    return None


def kingdom_of(ids):
    for taxid in KINGDOMS:
        if taxid in ids:
            return taxid
    return None


def resolve_name(name, query_taxid, parent, names):
    text = str(name).strip()
    if text.isdigit():
        return int(text)
    hits = names.get(text.lower(), [])
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0]
    query_line = set(lineage(query_taxid, parent))
    on_line = [taxid for taxid in hits if taxid in query_line]
    return on_line[0] if on_line else hits[0]


def age_bin(age_taxid, query_taxid, parent, rank):
    query_ids = set(lineage(query_taxid, parent))
    age_ids = set(lineage(age_taxid, parent))
    query_domain = domain_of(query_ids)
    query_kingdom = kingdom_of(query_ids)
    level = rank.get(age_taxid, "")
    if age_taxid in (1, 131567) or (query_domain and query_domain not in age_ids):
        return "all_life"
    if level in RANKS_FINE or level.startswith("species"):
        return "family_or_genus"
    if query_domain == 2759 and (age_taxid == 2759 or (query_kingdom and query_kingdom not in age_ids and 2759 in age_ids)):
        return "eukaryotes"
    if query_kingdom and query_kingdom in age_ids:
        return "kingdom_only"
    if level in RANKS_ABOVE:
        return "kingdom_only"
    return "family_or_genus"


def classify(stratum, score, query_taxid, parent, rank, names):
    label = str(stratum).strip()
    lowered = label.lower()
    if any(lowered.startswith(flag) for flag in FLAGGED):
        return "flagged", None
    try:
        if float(score) <= 30:
            return "flagged", None
    except (TypeError, ValueError):
        pass
    age_taxid = resolve_name(label, query_taxid, parent, names)
    if age_taxid is None:
        return "unmapped_stratum", None
    return age_bin(age_taxid, query_taxid, parent, rank), age_taxid


def read_ages(out_dir, proteomes):
    frames = []
    tax_of = dict(zip(proteomes.proteome, proteomes.ncbi_taxonomy_id.astype(int)))
    for proteome, taxid in tax_of.items():
        done = out_dir / f"{proteome}.done"
        if not done.exists():
            continue
        matches = list((out_dir / proteome).glob("*_gene_ages.tsv"))
        if not matches:
            continue
        table = pd.read_csv(matches[0], sep="\t")
        table.columns = [column.lstrip("#") for column in table.columns]
        table["proteome"] = proteome
        table["query_taxid"] = taxid
        table["db_accession"] = table["gene"].astype(str)
        frames.append(table)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def attach(df):
    meta = pd.read_csv(META, sep="\t")
    keep = [column for column in ["db_accession", "tax_group7", "plddt_global", "organism_scientific", "ncbi_taxonomy_id"] if column in meta.columns]
    df = df.merge(meta[keep].drop_duplicates("db_accession"), on="db_accession", how="left")
    try:
        neff = pd.read_parquet(NEFF, columns=["db_accession", "neff"]).drop_duplicates("db_accession")
        df = df.merge(neff, on="db_accession", how="left")
    except Exception as exc:
        print("neff join skipped", exc, flush=True)
    try:
        disorder = pd.read_parquet(DISORDER, columns=["db_accession", "frac_disordered"]).drop_duplicates("db_accession")
        df = df.merge(disorder, on="db_accession", how="left")
    except Exception as exc:
        print("disorder join skipped", exc, flush=True)
    if PFAM.exists():
        pfam = pd.read_csv(PFAM, usecols=["target_name", "query_name", "i_Evalue"])
        pfam = pfam[pfam.i_Evalue < 1e-5]
        ugt = set(pfam.loc[pfam.target_name.eq("UDPGT"), "query_name"])
        bahd = set(pfam.loc[pfam.target_name.eq("Transferase"), "query_name"])
        df["family_flag"] = "other"
        df.loc[df.db_accession.isin(ugt), "family_flag"] = "UGT"
        df.loc[df.db_accession.isin(bahd), "family_flag"] = "BAHD"
    if "proteome" in df.columns:
        df["polyploid_proteome"] = df.proteome.isin(["SOYBN", "MAIZE"])
    return df


def write_summary(df):
    lines = [df.age_bin.value_counts(dropna=False).to_string(), ""]
    if "tax_group7" in df.columns:
        lines.append(pd.crosstab(df.tax_group7.fillna("NA"), df.age_bin, dropna=False).to_string())
    for flag in ("UGT", "BAHD"):
        if "family_flag" in df.columns:
            sub = df[df.family_flag.eq(flag)]
            lines.append(f"\n{flag} n={len(sub)}")
            if len(sub):
                lines.append(sub.age_bin.value_counts().to_string())
    text = "\n".join(lines) + "\n"
    SUMMARY.write_text(text)
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="/path/to/server_data/genEra/out")
    parser.add_argument("--proteomes", default="/path/to/server_data/genEra/queries/proteomes.tsv")
    parser.add_argument("--taxdump", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    taxdump = args.taxdump or (
        "/path/to/server_data/genEra/taxdump" if Path("/path/to/server_data/genEra/taxdump/nodes.dmp").exists()
        else "/path/to/server_data/afdb_v6/taxonomy/taxdump.tar.gz")
    parent, rank, names = load_taxdump(taxdump)
    if args.self_test:
        samples = [
            ("cellular organisms", 80),
            ("Eukaryota", 90),
            ("Viridiplantae", 100),
            ("Brassicaceae", 100),
            ("Possible contamination or HGT", 10),
        ]
        for stratum, score in samples:
            label, taxid = classify(stratum, score, 3702, parent, rank, names)
            print(f"{stratum}\t{label}\t{taxid}", flush=True)
        return
    proteomes = pd.read_csv(args.proteomes, sep="\t", header=None, names=["proteome", "ncbi_taxonomy_id"])
    ages = read_ages(Path(args.out_dir), proteomes)
    if ages.empty:
        print("no finished gene-age tables", flush=True)
        return
    assigned = [
        classify(stratum, score, int(taxid), parent, rank, names)
        for stratum, score, taxid in zip(ages.phylostratum, ages.taxonomic_representativeness, ages.query_taxid)
    ]
    ages["age_bin"] = [item[0] for item in assigned]
    ages["age_taxid"] = [item[1] for item in assigned]
    ages["d_template_min"] = pd.NA
    ages = attach(ages)
    tmp = OUT.with_suffix(".parquet.part")
    ages.to_parquet(tmp, index=False)
    tmp.replace(OUT)
    write_summary(ages)
    print(f"wrote {OUT} rows {len(ages):,}", flush=True)


if __name__ == "__main__":
    main()
