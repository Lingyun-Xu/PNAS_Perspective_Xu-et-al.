"""Count AFDB v6 proteins that have usable experimental PDB chains (SIFTS), under cumulative filters.

Protein sets: the 47 model-organism proteomes (fragmented proteins excluded, as in plot_plddt_density.load())
and, as an extension, the Swiss-Prot-only part of the merged set (as in plot_merged_7groups.build_merged()).

Chain-level filters (a protein passes a stage if at least one of its chains passes all filters up to it):
  1 any SIFTS chain
  2 X-ray or cryo-EM entry, resolution <= 3.5 A (RCSB resolution_combined)
  3 >= 50 observed residues mapped to the UniProt accession (SIFTS observed segments); >= 30 reported too
  4 initial release after 2018-04-30 (AF2 training cutoff)
  5 >= 95% identity between PDB SEQRES and the AFDB model sequence at SIFTS-mapped positions
  6 the PDB entry is not among the AF model's templates
  7 no template of the AF model is a chain of the same UniProt protein overlapping the scored region
Extra subsets: >= 30 residues, <= 2.5 A, proteins with no PDB entry released before the cutoff, chains
released after the template date seen in the protein's own proteome, all-PDB (any date), NMR.

Inputs are read-only: /path/to/server_data/afdb_v6/*.parquet and /path/to/server_data/sifts_accuracy/meta/*.
Outputs: /path/to/server_data/sifts_accuracy/counts/
Usage: python 04_count_candidates.py
"""
import gzip
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

AF = Path("/path/to/server_data/afdb_v6")
ROOT = Path("/path/to/server_data/sifts_accuracy")
META = ROOT / "meta"
OUT = ROOT / "counts"
AF_COLS = ["afdb_entry_id", "db_accession", "organism_scientific", "proteome_tar", "tax_group6", "tax_group7",
           "length", "n_templates", "template_chains", "uniprot_sequence_version_date"]
KEY = ["PDB", "CHAIN", "SP_PRIMARY"]
BIN_ORDER = {"0.0-2.0": 0, "2.0-2.5": 1, "2.5-3.0": 2, "3.0-3.5": 3}
BIN_UPPER = np.array([2.0, 2.5, 3.0, 3.5])
IDENT_MIN = 0.95
MIN_OVERLAP = 20
PRE = "2018-04-30_or_earlier"  # sorts before every release-window start (all >= 2018-05-01)
ORDER6 = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Viridiplantae"]
ORDER7 = ["Archaea", "Bacteria", "Protist", "Fungi", "Animalia", "Parasitic Worms", "Viridiplantae"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def load_af(name):
    df = pq.read_table(AF / name, columns=AF_COLS).to_pandas()
    fragmented = set(df.loc[~df.afdb_entry_id.str.endswith("-F1"), "db_accession"])
    df = df[~df.db_accession.isin(fragmented)].copy()
    df["proteome"] = df.proteome_tar.str.extract(r"_([A-Z0-9]+)_v6")[0]
    return df


def load_sets():
    prot = load_af("AF2_48_proteomes_v6.parquet")
    sp = load_af("AF2_swissprot_v6.parquet")
    sp = sp[sp.tax_group6 != "Other"].copy()
    species = lambda s: s.fillna("").str.split().str[:2].str.join(" ")
    worms = set(species(prot.loc[prot.tax_group7 == "Parasitic Worms", "organism_scientific"]))
    sp["tax_group7"] = np.where(species(sp.organism_scientific).isin(worms), "Parasitic Worms", sp.tax_group6)
    sp_only = sp[~sp.db_accession.isin(set(prot.db_accession))].copy()
    sp_only["proteome"] = None
    af = pd.concat([prot.assign(set="proteome"), sp_only.assign(set="swissprot_only")], ignore_index=True)
    assert af.db_accession.is_unique
    log(f"47 proteomes: {len(prot):,} proteins | Swiss-Prot-only: {len(sp_only):,}")
    return af


def read_sifts(name, accs):
    df = pd.read_csv(META / name, sep="\t", skiprows=1, dtype=str, keep_default_na=False)
    df = df[df.SP_PRIMARY.isin(accs)].copy()
    for c in ("RES_BEG", "RES_END", "SP_BEG", "SP_END"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = df[["RES_BEG", "RES_END", "SP_BEG", "SP_END"]].isna().any(axis=1)
    if bad.any():
        log(f"{name}: dropping {int(bad.sum())} rows with non-numeric ranges")
    return df[~bad].astype({c: int for c in ("RES_BEG", "RES_END", "SP_BEG", "SP_END")})


def union_length(df):
    """Number of distinct UniProt positions covered per (PDB, CHAIN, SP_PRIMARY)."""
    gid = df.groupby(KEY, sort=False).ngroup().to_numpy()
    b, e = df.SP_BEG.to_numpy(), df.SP_END.to_numpy()
    order = np.lexsort((b, gid))
    total = np.zeros(gid.max() + 1, dtype=np.int64)
    cg, cb, ce = -1, 0, -1
    for g, x, y in zip(gid[order].tolist(), b[order].tolist(), e[order].tolist()):
        if g != cg:
            if cg >= 0:
                total[cg] += ce - cb + 1
            cg, cb, ce = g, x, y
        elif x <= ce + 1:
            ce = max(ce, y)
        else:
            total[cg] += ce - cb + 1
            cb, ce = x, y
    if cg >= 0:
        total[cg] += ce - cb + 1
    keys = df.assign(_g=gid).drop_duplicates("_g").sort_values("_g")[KEY].reset_index(drop=True)
    return keys.assign(n=total)


def read_seqres(wanted):
    seqs, key = {}, None
    with gzip.open(META / "pdb_seqres.txt.gz", "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                k = line[1:].split(None, 1)[0]
                key = k if k in wanted else None
            elif key is not None:
                seqs[key] = line.strip()
                key = None
    return seqs


def read_af_seqs(accs):
    seqs = {}
    for name in ("AF2_48_proteomes_v6.parquet", "AF2_swissprot_v6.parquet"):
        pf = pq.ParquetFile(AF / name)
        for batch in pf.iter_batches(batch_size=50_000,
                                     columns=["afdb_entry_id", "db_accession", "AAseq_one_letter_code"]):
            for e, a, s in zip(*(batch.column(i).to_pylist() for i in range(3))):
                if a in accs and a not in seqs and e.endswith("-F1") and s:
                    seqs[a] = s
    return seqs


def identity(seg, seqres, afseq):
    """Per chain: compared positions, mismatches (X in SEQRES ignored; positions past either sequence count)."""
    rows = {}
    for p, c, a, rb, re_, sb, se in zip(seg.PDB, seg.CHAIN, seg.SP_PRIMARY, seg.RES_BEG, seg.RES_END,
                                        seg.SP_BEG, seg.SP_END):
        r = rows.setdefault((p, c, a), [0, 0, 0])
        s1, s2 = seqres.get(f"{p}_{c}"), afseq.get(a)
        if s1 is None or s2 is None:
            r[2] = 1
            continue
        n = min(re_ - rb, se - sb) + 1
        x = np.frombuffer(s1[rb - 1:rb - 1 + n].encode(), np.uint8)
        y = np.frombuffer(s2[sb - 1:sb - 1 + n].encode(), np.uint8)
        m = min(len(x), len(y))
        valid = x[:m] != ord("X")
        r[0] += int(valid.sum()) + (n - m)
        r[1] += int(((x[:m] != y[:m]) & valid).sum()) + (n - m)
    out = pd.DataFrame([(*k, *v) for k, v in rows.items()], columns=KEY + ["id_compared", "id_mismatch", "id_missing"])
    out["id_frac"] = 1 - out.id_mismatch / out.id_compared.clip(lower=1)
    return out


def entry_metadata():
    etype = pd.read_csv(META / "pdb_entry_type.txt", sep="\t", header=None, names=["PDB", "etype", "emethod"],
                        dtype=str)
    bins = pd.read_csv(META / "rcsb_resolution_bins.tsv", sep="\t", dtype=str)
    bins["PDB"] = bins.pdb_id.str.lower()
    bins["bin_i"] = bins.res_bin.map(BIN_ORDER)
    bins = bins.sort_values("bin_i").drop_duplicates("PDB")[["PDB", "bin_i", "method"]]
    res = {}
    with open(META / "resolu.idx") as fh:
        for line in fh:
            parts = line.split(";")
            if len(parts) == 2 and len(parts[0].strip()) == 4:
                try:
                    res[parts[0].strip().lower()] = float(parts[1])
                except ValueError:
                    pass
    rel = pd.read_csv(META / "rcsb_release_windows.tsv", sep="\t", dtype=str)
    rel["PDB"] = rel.pdb_id.str.lower()
    meta = etype.merge(bins, on="PDB", how="left").merge(rel[["PDB", "window_start"]], on="PDB", how="left")
    meta["resolu"] = meta.PDB.map(res)
    up = np.where(meta.bin_i.notna(), BIN_UPPER[meta.bin_i.fillna(0).astype(int)], np.nan)
    meta["res_num"] = np.where(meta.resolu > 0, meta.resolu, up)
    return meta


def template_tables(af, ch, meta):
    """Own-entry template flag per chain, same-protein overlapping template flag, template release dates."""
    keyset = {(p, c, a): (lo, hi) for p, c, a, lo, hi in zip(ch.PDB, ch.CHAIN, ch.SP_PRIMARY, ch.sp_min, ch.sp_max)}
    post = meta[meta.window_start.notna()]
    rel = dict(zip(post.PDB, post.window_start))
    current = set(meta.PDB)
    own, same_ranges, latest = {}, {}, []
    n_tpl = n_not_current = 0
    for a, tch, prot, sv in zip(af.db_accession, af.template_chains, af.proteome, af.uniprot_sequence_version_date):
        if tch is None or len(tch) == 0:
            continue
        pdbs, ranges, dates = set(), [], []
        for t in tch:
            p, _, c = t.partition("_")
            p = p.lower()
            pdbs.add(p)
            n_tpl += 1
            n_not_current += p not in current
            if (p, c, a) in keyset:
                ranges.append(keyset[(p, c, a)])
            dates.append(rel.get(p, PRE))
        own[a] = pdbs
        if ranges:
            same_ranges[a] = ranges
        latest.append((a, prot, (sv or "")[:4], max(dates)))
    log(f"template chains: {n_tpl:,}, not in current PDB: {n_not_current:,}")
    ch["own_template"] = [p in own.get(a, ()) for p, a in zip(ch.PDB, ch.SP_PRIMARY)]
    ch["sameprot_template"] = [
        any(min(hi, h) - max(lo, l) + 1 >= MIN_OVERLAP for l, h in same_ranges.get(a, ()))
        for a, lo, hi in zip(ch.SP_PRIMARY, ch.sp_min, ch.sp_max)]
    ch["sameprot_template_any"] = ch.SP_PRIMARY.isin(set(same_ranges))
    return pd.DataFrame(latest, columns=["db_accession", "proteome", "seq_version_year", "latest_template_release"])


def template_release_summary(lat, af):
    lat = lat.merge(af[["db_accession", "set", "tax_group7"]], on="db_accession")
    lat["post2018"] = lat.latest_template_release != PRE
    by_win = lat.groupby(["set", "latest_template_release"]).size().unstack(0, fill_value=0)
    by_win.to_csv(OUT / "template_latest_release_window_counts.csv")
    log("models by release window of their most recent template (all models with templates):\n"
        + by_win.tail(40).to_string())

    def agg(g):
        post = g.loc[g.post2018, "latest_template_release"]
        q = post.sort_values()
        return pd.Series({"n_models_with_templates": len(g), "frac_any_post2018_template": round(g.post2018.mean(), 4),
                          "latest_window": q.iloc[-1] if len(q) else None,
                          "p99_window": q.iloc[int(0.99 * (len(q) - 1))] if len(q) else None,
                          "p999_window": q.iloc[int(0.999 * (len(q) - 1))] if len(q) else None})
    p = lat[lat.set == "proteome"].groupby("proteome").apply(agg)
    p.to_csv(OUT / "template_release_by_proteome.csv")
    s = lat.groupby(["set", "seq_version_year"]).apply(agg)
    s.to_csv(OUT / "template_release_by_seqyear.csv")
    log("latest template release window per proteome:\n" + p.to_string())
    log("by UniProt sequence-version year:\n" + s.to_string())
    return p


def count_table(af, passed, by, order=None):
    rows = []
    for name, sub in af.groupby(by, dropna=False):
        r = {by: name, "n_proteins": len(sub)}
        for st, accs in passed.items():
            r[st] = int(sub.db_accession.isin(accs).sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    if order:
        t[by] = pd.Categorical(t[by], [o for o in order if o in set(t[by])])
        t = t.sort_values(by)
    tot = {by: "TOTAL", "n_proteins": int(t.n_proteins.sum())}
    tot.update({st: int(t[st].sum()) for st in passed})
    return pd.concat([t, pd.DataFrame([tot])], ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    af = load_sets()
    accs = set(af.db_accession)
    seg = read_sifts("pdb_chain_uniprot.tsv.gz", accs)
    obs = read_sifts("uniprot_segments_observed.tsv.gz", accs)
    log(f"SIFTS segments for our proteins: {len(seg):,} (observed segments {len(obs):,})")

    ch = union_length(seg).rename(columns={"n": "n_mapped"})
    rng = seg.groupby(KEY).agg(sp_min=("SP_BEG", "min"), sp_max=("SP_END", "max")).reset_index()
    ch = ch.merge(rng, on=KEY).merge(union_length(obs).rename(columns={"n": "n_obs"}), on=KEY, how="left")
    ch["n_obs"] = ch.n_obs.fillna(0).astype(int)
    log(f"chains: {len(ch):,}; entries: {ch.PDB.nunique():,}; proteins: {ch.SP_PRIMARY.nunique():,}")

    seqres = read_seqres(set(ch.PDB + "_" + ch.CHAIN))
    afseq = read_af_seqs(set(ch.SP_PRIMARY))
    log(f"SEQRES found for {len(seqres):,} chains; AF sequences for {len(afseq):,} proteins")
    ch = ch.merge(identity(seg, seqres, afseq), on=KEY, how="left")
    ch["ident_ok"] = (ch.id_missing == 0) & (ch.id_frac >= IDENT_MIN)
    lens = dict(zip(af.db_accession, af.length))
    ch["beyond_af_length"] = ch.sp_max > ch.SP_PRIMARY.map(lens)

    meta = entry_metadata()
    ch = ch.merge(meta[["PDB", "emethod", "bin_i", "method", "res_num", "window_start"]], on="PDB", how="left")
    ch["xray_em35"] = ch.bin_i.notna()
    ch["post2018"] = ch.window_start.notna()
    lat = template_tables(af, ch, meta)
    tpl_cut = template_release_summary(lat, af)

    pre = set(ch.loc[~ch.post2018, "SP_PRIMARY"])
    ch["protein_in_pdb_pre2018"] = ch.SP_PRIMARY.isin(pre)
    prot_of = dict(zip(af.db_accession, af.proteome))
    cut = tpl_cut.latest_window.to_dict()
    ch["after_proteome_tpl_window"] = [
        bool(w) and isinstance(w, str) and cut.get(prot_of.get(a)) is not None and w > cut[prot_of.get(a)]
        for w, a in zip(ch.window_start, ch.SP_PRIMARY)]

    s = {}
    s["1_any_sifts"] = pd.Series(True, index=ch.index)
    s["2_xray_em_le3.5A"] = s["1_any_sifts"] & ch.xray_em35
    s["3a_obs_ge30"] = s["2_xray_em_le3.5A"] & (ch.n_obs >= 30)
    s["3b_obs_ge50"] = s["2_xray_em_le3.5A"] & (ch.n_obs >= 50)
    s["4_post_2018-04-30"] = s["3b_obs_ge50"] & ch.post2018
    s["5_identity_ge95"] = s["4_post_2018-04-30"] & ch.ident_ok
    s["6_not_own_template"] = s["5_identity_ge95"] & ~ch.own_template
    s["7_no_sameprot_template"] = s["6_not_own_template"] & ~ch.sameprot_template
    s["x_primary_obs_ge30"] = s["3a_obs_ge30"] & ch.post2018 & ch.ident_ok & ~ch.own_template
    s["x_primary_le2.5A"] = s["6_not_own_template"] & (ch.bin_i <= 1)
    s["x_novel_protein"] = s["6_not_own_template"] & ~ch.protein_in_pdb_pre2018
    s["x_after_tpl_window"] = s["6_not_own_template"] & ch.after_proteome_tpl_window
    s["x_allpdb_secondary"] = s["3b_obs_ge50"] & ch.ident_ok & ~ch.own_template
    s["x_nmr_post2018"] = ((ch.emethod == "NMR") & (ch.n_obs >= 50) & ch.post2018 & ch.ident_ok
                           & ~ch.own_template)
    for k, v in s.items():
        ch[f"s_{k}"] = v
    passed = {k: set(ch.loc[v, "SP_PRIMARY"]) for k, v in s.items()}

    keep = KEY + ["n_mapped", "n_obs", "sp_min", "sp_max", "id_compared", "id_mismatch", "id_frac", "ident_ok",
                  "beyond_af_length", "emethod", "method", "bin_i", "res_num", "window_start", "own_template",
                  "sameprot_template", "sameprot_template_any", "protein_in_pdb_pre2018",
                  "after_proteome_tpl_window"] + [f"s_{k}" for k in s]
    ch[keep].to_csv(OUT / "chains_candidates.tsv.gz", sep="\t", index=False)

    prot = af[af.set == "proteome"]
    spo = af[af.set == "swissprot_only"]
    tables = {
        "counts_group6.csv": count_table(prot, passed, "tax_group6", ORDER6),
        "counts_group7.csv": count_table(prot, passed, "tax_group7", ORDER7),
        "counts_swissprot_only_group6.csv": count_table(spo, passed, "tax_group6", ORDER6),
        "counts_swissprot_only_group7.csv": count_table(spo, passed, "tax_group7", ORDER7),
    }
    org = count_table(prot, passed, "proteome")
    names = prot.groupby("proteome").agg(organism=("organism_scientific", "first"), tax_group7=("tax_group7", "first"))
    org = org.merge(names, left_on="proteome", right_index=True, how="left")
    tables["counts_organism.csv"] = org.sort_values(["tax_group7", "6_not_own_template"])
    for name, t in tables.items():
        t.to_csv(OUT / name, index=False)
        log(f"{name}\n{t.to_string(index=False)}")

    plants = spo[spo.tax_group6 == "Viridiplantae"]
    top = plants[plants.db_accession.isin(passed["6_not_own_template"])].organism_scientific.value_counts()
    log(f"Swiss-Prot-only plants in primary set, by organism (top 15 of {len(top)}):\n{top.head(15).to_string()}")

    sel = ch[s["6_not_own_template"]].sort_values(["SP_PRIMARY", "n_obs", "bin_i", "res_num"],
                                                     ascending=[True, False, True, True])
    best = sel.drop_duplicates("SP_PRIMARY").merge(af[["db_accession", "set", "tax_group6", "tax_group7", "proteome"]],
                                                   left_on="SP_PRIMARY", right_on="db_accession")
    best.to_csv(OUT / "best_chain_primary.tsv", sep="\t", index=False)
    allpdb = ch[s["x_allpdb_secondary"]].sort_values(["SP_PRIMARY", "n_obs", "bin_i", "res_num"],
                                                        ascending=[True, False, True, True]).drop_duplicates("SP_PRIMARY")
    lists = {
        "entries_primary_best_47.txt": best.loc[best.set == "proteome", "PDB"],
        "entries_primary_best_swissprot_only.txt": best.loc[best.set == "swissprot_only", "PDB"],
        "entries_primary_all_47.txt": sel.loc[sel.SP_PRIMARY.isin(set(prot.db_accession)), "PDB"],
        "entries_allpdb_best_47.txt": allpdb.loc[allpdb.SP_PRIMARY.isin(set(prot.db_accession)), "PDB"],
    }
    em = set(meta.loc[meta.emethod == "EM", "PDB"])
    for name, ids in lists.items():
        u = sorted(set(ids))
        (OUT / name).write_text("\n".join(u) + "\n")
        log(f"{name}: {len(u):,} unique entries ({sum(i in em for i in u):,} cryo-EM)")
    log(f"primary best chains: median observed mapped residues {best.n_obs.median():.0f}, "
        f"median identity {best.id_frac.median():.4f}, cryo-EM {int((best.emethod == 'EM').sum()):,}")
    log("chain-level diagnostics (stage 4 chains): "
        f"identity fail {int((s['4_post_2018-04-30'] & ~ch.ident_ok).sum()):,}, "
        f"SEQRES or AF sequence missing {int((s['4_post_2018-04-30'] & (ch.id_missing > 0)).sum()):,}, "
        f"mapped beyond AF length {int((s['4_post_2018-04-30'] & ch.beyond_af_length).sum()):,}, "
        f"own entry was template {int((s['5_identity_ge95'] & ch.own_template).sum()):,}")
    log("done")


if __name__ == "__main__":
    main()
