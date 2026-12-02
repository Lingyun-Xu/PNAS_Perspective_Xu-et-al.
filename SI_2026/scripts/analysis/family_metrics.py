#!/usr/bin/env python3
"""Family-size measures for sel3800 and pdb3825 (full-length proteins and solved constructs).

  mmseqs   number of other plant proteins (182,286 unique Viridiplantae sequences of the merged AFDB v6 set)
           found by MMseqs2 easy-search (E <= 1e-5, >= 50% coverage of both sequences, up to 5,000 hits);
           identical sequences are not counted. Also counted: hits >= 40% identity, hits in the four
           crop/model proteomes (Arabidopsis, rice, maize, soybean).
  embed    mean ESM-2 distance to all plant sequences (= average homolog distance) and the number of plant
           sequences within distance 1.0 / 1.5 / 2.0 (identical sequences excluded).
  pfam     parse hmmscan --cut_ga domtblout files of pdb3825 (written by the cluster job).
"""
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6/campaign")

import numpy as np
import pandas as pd

import plant_library_distances as pl
import select_plants as sp

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
CAMP = ROOT / "campaign"
P = CAMP / "pdb3825"
OUT = P / "family_metrics"
CROPS = {"Arabidopsis thaliana", "Glycine max", "Oryza sativa subsp. japonica", "Zea mays"}
RADII = (1.0, 1.5, 2.0)


def md5(seq):
    return hashlib.md5(str(seq).upper().encode()).hexdigest()


def queries(af):
    seq_of = dict(zip(af.seq_id, af.sequence))
    rows = []
    # baselines: random plant proteins without a PDB structure (not selected), overall and with sel3800's species mix
    plants = af[af.tax_group7.eq("Viridiplantae") & ~af.in_pdb.fillna(False).astype(bool)].drop_duplicates("seq_id")
    chosen = set()
    for tag in ("3800",):
        chosen |= set(pd.read_csv(CAMP / f"selection_{tag}" / "selected_sequences.tsv", sep="\t", dtype=str).seq_id)
    pool = plants[~plants.seq_id.isin(chosen)]
    for r in pool.sample(3800, random_state=0).itertuples():
        rows.append(("random_pool", r.seq_id, r.db_accession, r.sequence, "af", r.seq_id))
    mix = pd.read_csv(CAMP / "selection_3800" / "selected_sequences.tsv", sep="\t", dtype=str).drop_duplicates(
        "seq_id").organism_scientific.value_counts()
    for org, n in mix.items():
        cand = pool[pool.organism_scientific.eq(org)]
        for r in cand.sample(min(n, len(cand)), random_state=0).itertuples():
            rows.append(("random_matched", r.seq_id, r.db_accession, r.sequence, "af", r.seq_id))
    for tag in ("3800",):
        sel = pd.read_csv(CAMP / f"selection_{tag}" / "selected_sequences.tsv", sep="\t", dtype=str)
        for r in sel.drop_duplicates("seq_id").itertuples():
            rows.append((f"sel{tag}", r.seq_id, r.representative_accession, seq_of[r.seq_id], "af", r.seq_id))
    t = pd.read_csv(P / "pdb3825_table.tsv", sep="\t", dtype=str)
    acc_sid = dict(zip(af.db_accession, af.seq_id))
    for r in t[t.sequence_source.ne("construct")].drop_duplicates("query_id").itertuples():
        sid = acc_sid.get(r.accession)
        rows.append(("pdb3825_full", r.query_id, r.accession, r.full_seq, "af" if sid else "", sid or ""))
    for r in t.itertuples():
        rows.append(("pdb3825_construct", f"pdb_{r.embed_id}", r.accession if isinstance(r.accession, str) else "",
                     r.construct_seq, "pdb", r.embed_id))
    q = pd.DataFrame(rows, columns=["set", "query_id", "accession", "sequence", "emb_kind", "emb_key"])
    q["qkey"] = q.set + ":" + q.query_id
    return q


def run_mmseqs(q, plants):
    work = OUT / "mmseqs"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "targets.fasta").open("w") as fh:
        for sid, seq in zip(plants.seq_id, plants.sequence):
            fh.write(f">{sid}\n{seq}\n")
    with (work / "queries.fasta").open("w") as fh:
        for k, seq in zip(q.qkey, q.sequence):
            fh.write(f">{k}\n{seq}\n")
    res = work / "hits_qcov.m8"
    if not res.exists():
        # query coverage >= 0.5 in the search; the stricter both-sequence criterion is applied below via tcov
        subprocess.run([str(CAMP / "tools" / "bin" / "mmseqs"), "easy-search", str(work / "queries.fasta"),
                        str(work / "targets.fasta"), str(res), str(work / "tmp"), "-e", "1e-5", "-c", "0.5",
                        "--cov-mode", "2", "--max-seqs", "5000", "--threads", "8",
                        "--format-output", "query,target,fident,evalue,bits,qcov,tcov"], check=True)
    hits = pd.read_csv(res, sep="\t", names=["qkey", "target", "fident", "evalue", "bits", "qcov", "tcov"],
                       dtype={"qkey": str, "target": str})
    t_md5 = dict(zip(plants.seq_id, plants.md5))
    q_md5 = dict(zip(q.qkey, q.sequence.map(md5)))
    hits = hits[hits.target.map(t_md5) != hits.qkey.map(q_md5)]
    n_qcov = hits.groupby("qkey").target.nunique()
    hits = hits[hits.tcov >= 0.5]
    crop = set(plants.loc[plants.organism_scientific.isin(CROPS), "seq_id"])
    g = hits.groupby("qkey")
    out = pd.DataFrame({"n_plant_homologs": g.target.nunique(), "n_plant_homologs_qcov": n_qcov,
                        "n_plant_homologs_id40": hits[hits.fident >= 0.4].groupby("qkey").target.nunique(),
                        "n_crop4_homologs": hits[hits.target.isin(crop)].groupby("qkey").target.nunique(),
                        "max_identity_other": g.fident.max()})
    out = out.reindex(q.qkey).fillna({"n_plant_homologs": 0, "n_plant_homologs_qcov": 0,
                                      "n_plant_homologs_id40": 0, "n_crop4_homologs": 0})
    out["homolog_search_capped"] = out.n_plant_homologs >= 4990
    return out


def embed_metrics(q, plants):
    lib, lib_index = pl.load_subset(sp.AF_DIRS, set(plants.seq_id))
    lib_md5 = np.array([None] * len(lib), dtype=object)
    for sid, h in zip(plants.seq_id, plants.md5):
        if sid in lib_index:
            lib_md5[lib_index[sid]] = h
    lib_norm = np.einsum("ij,ij->i", lib, lib).astype(np.float32)
    af_keys = set(q.loc[q.emb_kind.eq("af"), "emb_key"])
    pdb_keys = set(q.loc[q.emb_kind.eq("pdb"), "emb_key"])
    af_emb, af_index = pl.load_subset(sp.AF_DIRS, af_keys)
    pdb_emb, pdb_index = pl.load_subset(sp.PDB_DIRS, pdb_keys)
    rows = {}
    todo = [(k, kind, key, md5(s)) for k, kind, key, s in zip(q.qkey, q.emb_kind, q.emb_key, q.sequence)]
    for start in range(0, len(todo), 512):
        block = []
        for k, kind, key, h in todo[start:start + 512]:
            if kind == "af" and key in af_index:
                block.append((k, af_emb[af_index[key]], h))
            elif kind == "pdb" and key in pdb_index:
                block.append((k, pdb_emb[pdb_index[key]], h))
        if not block:
            continue
        x = np.stack([b[1] for b in block]).astype(np.float32)
        d2 = x @ lib.T
        d2 *= -2
        d2 += np.einsum("ij,ij->i", x, x)[:, None]
        d2 += lib_norm
        np.maximum(d2, 0, out=d2)
        d = np.sqrt(d2)
        for i, (k, _, h) in enumerate(block):
            same = lib_md5 == h
            di = d[i]
            row = {"d_homolog_mean": float(di.mean())}
            other = di[~same]
            for r in RADII:
                row[f"n_within_{r}"] = int((other < r).sum())
            rows[k] = row
        print(f"embed {min(start + 512, len(todo)):,}/{len(todo):,}", flush=True)
    return pd.DataFrame.from_dict(rows, orient="index")


def parse_pfam(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        p = line.split()
        if len(p) >= 14:
            rows.append((p[3], p[0], p[1], float(p[12])))
    hits = pd.DataFrame(rows, columns=["query_id", "pfam_name", "pfam_acc", "i_evalue"])
    g = hits.sort_values("i_evalue").groupby("query_id")
    return pd.DataFrame({"pfam_domain_hits": g.size(), "pfam_unique_families": g.pfam_acc.nunique(),
                         "pfam_best_accession": g.pfam_acc.first(), "pfam_best_family": g.pfam_name.first(),
                         "has_duf": g.pfam_name.apply(lambda s: s.str.startswith("DUF").any())})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    af = pd.read_parquet(ROOT / "af_queries.parquet",
                         columns=["db_accession", "seq_id", "sequence", "tax_group7", "organism_scientific",
                                  "in_pdb", "plddt_global"])
    af["seq_id"] = af.seq_id.astype(str)
    af["db_accession"] = af.db_accession.astype(str)
    plants = af[af.tax_group7.eq("Viridiplantae")].drop_duplicates("seq_id").copy()
    plants["md5"] = plants.sequence.map(md5)
    print(f"plant target sequences {len(plants):,}", flush=True)
    q = queries(af)
    print(q.groupby("set").size().to_string(), flush=True)
    mm = run_mmseqs(q, plants)
    em = embed_metrics(q, plants)
    res = q.drop(columns=["sequence"]).set_index("qkey").join(mm).join(em)
    res["length"] = q.set_index("qkey").sequence.str.len()
    plddt = af.drop_duplicates("db_accession").set_index("db_accession").plddt_global.astype(float)
    if plddt.max() <= 1.5:
        plddt = plddt * 100
    res["plddt"] = res.accession.map(plddt)
    res["organism"] = res.accession.map(af.drop_duplicates("db_accession").set_index("db_accession").organism_scientific)
    res.reset_index().to_csv(OUT / "family_metrics.tsv", sep="\t", index=False)
    for name in ("fulllength", "constructs"):
        dom = P / "pfam" / f"{name}.domtblout"
        if dom.exists():
            parse_pfam(dom).to_csv(P / "pfam" / f"pdb3825_pfam_{name}.tsv", sep="\t")
    print(res.groupby("set")[["n_plant_homologs", "n_plant_homologs_id40", "d_homolog_mean", "n_within_1.5"]]
          .median().to_string(), flush=True)
    (OUT / "DONE").write_text("done\n")
    print("FAMILY_METRICS_DONE", flush=True)


if __name__ == "__main__":
    main()
