#!/usr/bin/env python3
"""Lineage strata from homologs inside the 47 proteomes.

eggNOG labels the root copy of almost every hit, so its broadest taxid cannot
separate plant-only and family-only proteins. This search asks a presence
question instead: does the protein have a homolog, at E-value 1e-5 and query
coverage 0.5, in another domain, another kingdom, another family, or only the
same family? The target is this panel, not all of NCBI nr. A miss means no
homolog among these species, not no homolog in nature.

Species-only proteins are kept as their own label. Rice/maize, mouse/rat, and
the two Trypanosoma species are the same-family pairs in this panel.
"""
import shutil
import subprocess
import sys
from pathlib import Path

MMSEQS = "/path/to/server_data/conservation/bin/mmseqs"
FASTA_DIR = Path("/path/to/server_data/conservation/fastas")
ROOT = Path("/path/to/server_data/conservation/panel_search")
META = Path("/path/to/server_data/conservation/query_meta.tsv")
NEFF = Path("/path/to/server_data/neff_v6/merged_neff.parquet")
DISORDER = Path("/path/to/server_data/disorder/results/merged_per_protein.parquet")
PFAM = Path("/path/to/server_data/disorder/inputs/pfam_domains_for_all_plants.csv")
OUT = Path("/path/to/server_data/conservation/panel_strata.parquet")

PLANTS = ["ARATH", "SOYBN", "ORYSJ", "MAIZE"]
ANIMALS = ["CAEEL", "DANRE", "DROME", "HUMAN", "MOUSE", "RAT"]
WORMS = ["BRUMA", "DRAME", "ONCVO", "SCHMA", "STRER", "TRITR", "WUCBA"]
METAZOA = ANIMALS + WORMS
FUNGI = ["AJECG", "CANAL", "9EURO1", "9EURO2", "9PEZI1", "PARBA", "YEAST", "SCHPO", "SPOS1"]
PROTIST = ["DICDI", "LEIIN", "PLAF7", "TRYB2", "TRYCC"]
BACTERIA = ["CAMJE", "ENTFC", "ECOLI", "HAEIN", "HELPY", "KLEPH", "MYCLE", "MYCTU",
            "NEIG1", "9NOCA1", "PSEAE", "SALTY", "SHIDS", "STAA8", "STRR6"]
ARCHAEA = ["METJA"]
PROK = BACTERIA + ARCHAEA
EUK_GROUPS = {"plants": PLANTS, "metazoa": METAZOA, "fungi": FUNGI, "protist": PROTIST}
SAME_FAMILY = {
    "ORYSJ": ["MAIZE"], "MAIZE": ["ORYSJ"],
    "MOUSE": ["RAT"], "RAT": ["MOUSE"],
    "TRYB2": ["TRYCC"], "TRYCC": ["TRYB2"],
}
KINGDOM = {}
for name, members in EUK_GROUPS.items():
    for proteome in members:
        KINGDOM[proteome] = name
for proteome in BACTERIA:
    KINGDOM[proteome] = "bacteria"
for proteome in ARCHAEA:
    KINGDOM[proteome] = "archaea"


def concat(proteomes, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as out:
        for proteome in proteomes:
            with (FASTA_DIR / f"{proteome}.fa").open("rb") as src:
                shutil.copyfileobj(src, out)
    tmp.replace(dest)
    return dest


def jobs():
    """Each job is (name, query proteomes, target proteomes, relation)."""
    found = []
    found.append(("euk_vs_prok", [p for g in EUK_GROUPS.values() for p in g], PROK, "outside_domain"))
    found.append(("prok_vs_euk", PROK, [p for g in EUK_GROUPS.values() for p in g], "outside_domain"))
    found.append(("bact_vs_arch", BACTERIA, ARCHAEA, "outside_domain"))
    found.append(("arch_vs_bact", ARCHAEA, BACTERIA, "outside_domain"))
    for left, lmembers in EUK_GROUPS.items():
        for right, rmembers in EUK_GROUPS.items():
            if left == right:
                continue
            found.append((f"{left}_vs_{right}", lmembers, rmembers, "other_kingdom"))
    within = {
        "plants": PLANTS, "metazoa": METAZOA, "fungi": FUNGI, "protist": PROTIST,
        "bacteria": BACTERIA,
    }
    for proteome, members in ((p, m) for m in within.values() for p in m):
        family = SAME_FAMILY.get(proteome, [])
        others = [p for p in members if p != proteome and p not in family]
        if others:
            found.append((f"{proteome}_vs_otherfam", [proteome], others, "other_family"))
        if family:
            found.append((f"{proteome}_vs_samefam", [proteome], family, "same_family"))
    return found


def search(name, queries, targets, threads):
    qfa = concat(queries, ROOT / "queries" / f"{name}.fa")
    tfa = concat(targets, ROOT / "targets" / f"{name}.fa")
    m8 = ROOT / "hits" / f"{name}.m8"
    done = ROOT / "hits" / f"{name}.done"
    m8.parent.mkdir(parents=True, exist_ok=True)
    if done.exists():
        print(f"skip {name}", flush=True)
        return
    tmp = ROOT / "tmp" / name
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    cmd = [MMSEQS, "easy-search", str(qfa), str(tfa), str(m8), str(tmp),
           "--threads", str(threads), "-e", "1e-5", "-c", "0.5", "--cov-mode", "0",
           "--max-seqs", "1", "-s", "5.7",
           "--format-output", "query,target,pident,evalue,qcov"]
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    done.write_text("ok\n")


def load_hits(relation_of):
    import pandas as pd
    rows = []
    for path in sorted((ROOT / "hits").glob("*.m8")):
        relation = relation_of.get(path.stem)
        if relation is None or path.stat().st_size == 0:
            continue
        hit = pd.read_csv(path, sep="\t", header=None,
                          names=["db_accession", "target", "pident", "evalue", "qcov"])
        hit["relation"] = relation
        rows.append(hit)
    if not rows:
        return pd.DataFrame(columns=["db_accession", "relation"])
    hits = pd.concat(rows, ignore_index=True)
    return hits.sort_values("evalue").drop_duplicates(["db_accession", "relation"])


def assign_bin(flags):
    if "outside_domain" in flags:
        return "universal"
    if "other_kingdom" in flags:
        return "eukaryote_wide"
    if "other_family" in flags:
        return "kingdom_only"
    if "same_family" in flags:
        return "family_or_genus"
    return "species_only"


def assign():
    import pandas as pd
    relation_of = {name: relation for name, _, _, relation in jobs()}
    meta = pd.read_csv(META, sep="\t")
    hits = load_hits(relation_of)
    if hits.empty:
        raise SystemExit("no hits yet")
    flags = hits.groupby("db_accession").relation.apply(set)
    meta["panel_bin"] = meta.db_accession.map(lambda acc: assign_bin(flags.get(acc, set())))
    best = hits.groupby("db_accession").evalue.min()
    meta["best_outgroup_evalue"] = meta.db_accession.map(best)
    try:
        neff = pd.read_parquet(NEFF, columns=["db_accession", "neff"])
        meta = meta.merge(neff.drop_duplicates("db_accession"), on="db_accession", how="left")
    except Exception as exc:
        print("neff join skipped", exc, flush=True)
    try:
        dis = pd.read_parquet(DISORDER, columns=["db_accession", "frac_disordered"])
        meta = meta.merge(dis.drop_duplicates("db_accession"), on="db_accession", how="left")
    except Exception as exc:
        print("disorder join skipped", exc, flush=True)
    if PFAM.exists():
        pf = pd.read_csv(PFAM, usecols=["target_name", "query_name", "i_Evalue"])
        pf = pf[pf.i_Evalue < 1e-5]
        ugt = set(pf.loc[pf.target_name.eq("UDPGT"), "query_name"])
        bahd = set(pf.loc[pf.target_name.eq("Transferase"), "query_name"])
        meta["family_flag"] = "other"
        meta.loc[meta.db_accession.isin(ugt), "family_flag"] = "UGT"
        meta.loc[meta.db_accession.isin(bahd), "family_flag"] = "BAHD"
    meta["polyploid_proteome"] = meta.proteome.isin(["SOYBN", "MAIZE"])
    tmp = OUT.with_suffix(".parquet.part")
    meta.to_parquet(tmp, index=False)
    tmp.replace(OUT)
    print(meta.panel_bin.value_counts().to_string(), flush=True)
    print(pd.crosstab(meta.tax_group7, meta.panel_bin).to_string(), flush=True)
    print(f"wrote {OUT}", flush=True)


def main():
    threads = sys.argv[2] if len(sys.argv) > 2 else "8"
    if len(sys.argv) > 1 and sys.argv[1] == "assign":
        assign()
        return
    for name, queries, targets, _relation in jobs():
        search(name, queries, targets, threads)
    print("SEARCH_DONE", flush=True)
    assign()


if __name__ == "__main__":
    main()
