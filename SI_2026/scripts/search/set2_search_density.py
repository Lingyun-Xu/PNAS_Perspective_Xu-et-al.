#!/usr/bin/env python3
"""Top-hit changes of HHsearch and Foldseek when sel3800 or pdb3825 is added to the baseline template pool
(source data of SI Figs. S13-S16 and Tables S28 and S29).

  comparison   before search                      after search
  sel3800      baseline (Sept 2026 PDB - pdb3825)  baseline + sel3800 (the 3,800 AFDB v6 models, named sel_AF-...)
  pdb3825      baseline                           September 2026 PDB (adds the 3,825 recent plant sequences)

Cohort, the same in both comparisons of a search: candidates (AFDB v6 plant proteins without a PDB chain) not in
sel3800, with a top hit in all three searches (HHsearch: probability >= 50%). HHsearch: the 25,688 UniClust30
representative alignments; Foldseek:
the AFDB v6 models of the candidates (main query database plus 246 further candidates searched
separately with the same options, extra_vs_*). x = Euclidean distance between the ESM-2 (650M) mean embeddings of the
protein and of its top hit (several embeddings behind one hit: the closest); y = average homolog distance d_avg
(round 0 of the selection, the candidate's own zero distance not counted; campaign/set2/evaluation.parquet).
Added top hit: the top hit after is a sel3800 model (HHsearch: the cluster representative, named sel_...), or for
pdb3825 an HHsearch cluster made only of pdb3825 sequences / a Foldseek chain of a pdb3825 sequence.
Also new coverage: candidates with no hit before and a hit after.
Writes campaign/figures/search_density_change_set2/: {hhsearch,foldseek}_cohort.tsv, {search}_{comp}_pairs.tsv,
summary.tsv, new_coverage.tsv.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6/campaign")
sys.path.insert(0, "/path/to/cluster/redo_PDB/ESM_embedding/template_v6/campaign/variants")   # common.py

import numpy as np
import pandas as pd

import plant_library_distances as pl
import select_plants as sp
from common import CAMP, ROOT, chain_map, foldseek_embed_ids, pdb3825_ids

OUT = CAMP / "figures" / "search_density_change_set2"
HH_MIN_PROB = 50.0     # HHsearch top hits below 50% probability are not counted (Foldseek: E <= 1e-3 in the search)
HH = {"pdbonly": "search_reps_pdbonly", "minus3825": "search_reps_minus3825", "set2": "search_reps_set2"}
FS = {"pdbonly": ["foldseek_pdbonly/search/plant_vs_pdbonly", "foldseek_set2/search/extra_vs_pdbonly"],
      "minus3825": ["foldseek_minus3825/search/plant_vs_minus3825", "foldseek_set2/search/extra_vs_minus3825"],
      "set2": ["foldseek_set2/search/plant_vs_set2", "foldseek_set2/search/extra_vs_set2"]}
COMPARISONS = [("sel3800", "minus3825", "set2"), ("pdb3825", "minus3825", "pdbonly")]


def log(msg):
    print(msg, flush=True)


def top_hh(folder):
    """top hit of each query, counted only with probability >= HH_MIN_PROB (as the hhprob50 run of the SI)"""
    rows, n_files = [], 0
    for path in (CAMP / folder / "by_acc").rglob("*.tsv"):
        n_files += 1
        df = pd.read_csv(path, sep="\t", dtype=str)
        if len(df) and df.status.iat[0] == "ok" and isinstance(df.top_name.iat[0], str) and df.top_name.iat[0]:
            if not pd.to_numeric(df.top_prob.iat[0], errors="coerce") >= HH_MIN_PROB:
                continue
            rows.append((df.db_accession.iat[0], df.top_name.iat[0]))
    log(f"  {folder}: {n_files:,} result files, {len(rows):,} with a hit")
    return dict(rows)


def top_fs(paths):
    frames = []
    for p in paths:
        frames.append(pd.read_csv(CAMP / p, sep="\t", header=None, usecols=[0, 1, 5], names=["q", "t", "bits"],
                                  dtype={"q": str, "t": str}))
    df = pd.concat(frames, ignore_index=True)
    top = df.sort_values(["q", "bits"], ascending=[True, False]).drop_duplicates("q")
    acc = top.q.str.extract(r"AF-([A-Za-z0-9]+)-F\d+")[0]
    return dict(zip(acc, top.t))


def hit_keys(name, by_chain, by_entry, acc_sid):
    m = re.match(r"sel_AF-([A-Za-z0-9]+)-F\d+", name)
    if m:
        sid = acc_sid.get(m.group(1))
        return [("af", sid)] if sid else []
    if name.startswith("pdb_"):
        return [("pdb", name[4:])]
    return [("pdb", e) for e in foldseek_embed_ids(name, by_chain, by_entry)]


def summarize(df, comp, search):
    x0, x1 = df.d_before.to_numpy(float), df.d_after.to_numpy(float)
    gain = x0 - x1
    moved = np.abs(gain) > 1e-6
    added = df.top_is_added.to_numpy(bool)
    g = gain[moved & added]
    other = moved & ~added
    names = df.loc[df.top_is_added, "top_after"].astype(str)
    return {"comparison": comp, "search": search, "n": len(df), "top_is_added": int(added.sum()),
            "distinct_added_structures_used": int(names.nunique()),
            "top10_added_share": float(names.value_counts().head(10).sum() / max(1, len(names))),
            "closer_added": int((g > 0).sum()), "farther_added": int((g < 0).sum()),
            "median_change_added": float(np.median(g)) if len(g) else None,
            "moved_other": int(other.sum()), "median_change_other": float(np.median(gain[other])) if other.any() else None,
            "mean_before": float(x0.mean()), "mean_after": float(x1.mean()),
            "frac_closer_by_0.1": float((gain >= 0.1).mean()), "frac_farther_by_0.1": float((gain <= -0.1).mean())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    af = pd.read_parquet(ROOT / "af_queries.parquet", columns=["db_accession", "seq_id", "tax_group7", "in_pdb",
                                                                "plddt_global"])
    af["db_accession"] = af.db_accession.astype(str)
    af["seq_id"] = af.seq_id.astype(str)
    plants = af[af.tax_group7.eq("Viridiplantae")]
    acc_sid = dict(zip(af.db_accession, af.seq_id))
    sel = pd.read_csv(CAMP / "selection_set2" / "selected_accessions.tsv", sep="\t", dtype=str)
    sel_seq = set(sel.seq_id)
    candidates = plants.loc[~plants.in_pdb.fillna(False).astype(bool)]
    pool = set(candidates.loc[~candidates.seq_id.isin(sel_seq), "db_accession"])
    ev = pd.read_parquet(CAMP / "set2" / "evaluation.parquet", columns=["seq_id", "d_avg_full"])
    davg = dict(zip(ev.seq_id.astype(str), ev.d_avg_full.astype(float)))
    log(f"candidates {len(candidates):,} accessions; pool minus sel3800 {len(pool):,}; d_avg for {len(davg):,} sequences")
    recent = pdb3825_ids()
    by_chain, by_entry = chain_map()
    labels = pd.read_csv(CAMP / "hhdb_pdbonly" / "cluster_labels.tsv", sep="\t")
    recent_clusters = set(labels.loc[labels.n_pdb3825.eq(labels.n_members) & labels.n_members.gt(0), "hmm_name"])

    tables, tops_all, need_af, need_pdb = {}, {}, set(), set()
    for search, loader, srcs in (("HHsearch", top_hh, HH), ("Foldseek", top_fs, FS)):
        tops = {k: loader(v) for k, v in srcs.items()}
        tops_all[search] = tops
        cohort = sorted(a for a in pool & set.intersection(*(set(t) for t in tops.values())) if acc_sid.get(a) in davg)
        log(f"{search}: cohort {len(cohort):,} " + " ".join(f"{k}={len(v):,}" for k, v in tops.items()))
        df = pd.DataFrame({"db_accession": cohort})
        df["seq_id"] = df.db_accession.map(acc_sid)
        df["d_average_homolog"] = df.seq_id.map(davg)
        for k, t in tops.items():
            df[f"top_{k}"] = df.db_accession.map(t)
            keys = [hit_keys(n, by_chain, by_entry, acc_sid) for n in df[f"top_{k}"]]
            df[f"keys_{k}"] = keys
            for ks in keys:
                for kind, key in ks:
                    (need_af if kind == "af" else need_pdb).add(key)
        need_af |= set(df.seq_id.dropna())
        tables[search] = df
    af_emb, af_index = pl.load_subset(sp.AF_DIRS, need_af)
    pdb_emb, pdb_index = pl.load_subset(sp.PDB_DIRS, need_pdb)
    log(f"embeddings af {af_emb.shape} pdb {pdb_emb.shape}")

    def dist(sid, keys):
        if sid not in af_index:
            return np.nan
        q = af_emb[af_index[sid]].astype(np.float64)
        best = np.nan
        for kind, key in keys:
            arr, idx = (af_emb, af_index) if kind == "af" else (pdb_emb, pdb_index)
            if key in idx:
                d = float(np.sqrt(((arr[idx[key]] - q) ** 2).sum()))
                best = d if np.isnan(best) else min(best, d)
        return best

    rows = []
    for search, df in tables.items():
        for k in HH:
            df[f"d_{k}"] = [dist(s, ks) for s, ks in zip(df.seq_id, df[f"keys_{k}"])]
        df = df.drop(columns=[c for c in df.columns if c.startswith("keys_")])
        tables[search] = df
        df.to_csv(OUT / f"{search.lower()}_cohort.tsv", sep="\t", index=False)
        for comp, before, after in COMPARISONS:
            sub = df[df[f"d_{before}"].notna() & df[f"d_{after}"].notna()].copy()
            sub["d_before"], sub["d_after"] = sub[f"d_{before}"], sub[f"d_{after}"]
            sub["top_after"] = sub[f"top_{after}"]
            top_after = sub.top_after.astype(str)
            if comp == "pdb3825":
                if search == "HHsearch":
                    sub["top_is_added"] = top_after.isin(recent_clusters)
                else:
                    sub["top_is_added"] = [any(k == "pdb" and e in recent for k, e in hit_keys(n, by_chain, by_entry, acc_sid))
                                           for n in top_after]
            else:
                sub["top_is_added"] = top_after.str.startswith("sel_")
            rows.append(summarize(sub, comp, search))
            sub[["db_accession", "d_average_homolog", "d_before", "d_after", "top_is_added", "top_after"]].to_csv(
                OUT / f"{search.lower()}_{comp}_pairs.tsv", sep="\t", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.tsv", sep="\t", index=False)
    log(summary.to_string(index=False))

    # new coverage: searched candidates with no hit before and a hit after
    plddt = af.drop_duplicates("db_accession").set_index("db_accession").plddt_global.astype(float)
    searched_fs = set()
    for lookup in (CAMP / "foldseek" / "queryDB.lookup", CAMP / "foldseek_set2" / "queryDB_extra.lookup"):
        searched_fs |= set(pd.read_csv(lookup, sep="\t", header=None, usecols=[1])[1]
                           .str.extract(r"AF-([A-Za-z0-9]+)-F\d+")[0].dropna())
    searched_hh = {p.stem for p in (CAMP / "search_reps" / "a3m").glob("*.a3m")}
    cov = []
    for search, searched in (("HHsearch", searched_hh), ("Foldseek", searched_fs)):
        tops = tops_all[search]
        cohort = pool & searched
        for comp, before, after in COMPARISONS:
            new = [a for a in cohort if a not in tops[before] and a in tops[after]]
            tnames = pd.Series([tops[after][a] for a in new], dtype=str)
            added = None if comp == "pdb3825" else int(tnames.str.startswith("sel_").sum())
            row = {"search": search, "comparison": comp, "searched_cohort": len(cohort),
                   "hit_before": sum(a in tops[before] for a in cohort), "hit_after": sum(a in tops[after] for a in cohort),
                   "new_coverage": len(new), "new_coverage_top_added": added,
                   "new_coverage_median_query_plddt": float(plddt.reindex(new).median()) if new else None}
            if added:
                sel_acc = tnames[tnames.str.startswith("sel_")].str.extract(r"sel_AF-([A-Za-z0-9]+)-F")[0]
                row["distinct_selected_models"] = int(sel_acc.nunique())
                row["selected_model_median_plddt"] = float(plddt.reindex(sel_acc).median())
            cov.append(row)
    cov = pd.DataFrame(cov)
    cov.to_csv(OUT / "new_coverage.tsv", sep="\t", index=False)
    log(cov.to_string(index=False))
    (OUT / "DONE").write_text("done\n")
    log("SEARCH_DENSITY_SET2_DONE")


if __name__ == "__main__":
    main()
