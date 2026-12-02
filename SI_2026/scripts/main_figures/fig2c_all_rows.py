#!/usr/bin/env python3
"""Main-text Fig. 2c (thermostability measurements by source-organism group) recomputed with all 1,841,285 rows of the
mega-scale stability dataset (Tsuboyama et al. 2023, Dataset 1; 6 Nov 2026).

The published panel used FireProtDB (53,445 rows), the first 1,048,575 rows of the mega-scale table (the spreadsheet row
limit; 792,710 rows were lost) and the Meltome Atlas (40,381 rows): 1,142,401 rows (Dataset S11, Fig2c).
Here:
  FireProtDB and Meltome Atlas rows   as published (Dataset S11 Fig2c tables; organism groups unchanged)
  mega-scale rows                     all 1,841,285 rows of Tsuboyama2023_Dataset1_20230416.csv. Each row is reduced to its
                                      entry (key_of): prefixes 'setN_' and 'v2..._' removed, then the name before '.pdb',
                                      a UniProt accession before its residue range, or the name before the first '_'.
                                      Groups: (1) the published entry -> group mapping of the 1,048,575 rows (Dataset S11),
                                      except the entries '1' and '3', which were PDB IDs such as 1E68 read as numbers;
                                      (2) PDB entries not in it: source organism of the first protein entity (RCSB Data API)
                                      classified by its NCBI lineage; (3) UniProt accessions: organism lineage (UniProt
                                      REST); (4) designed proteins and calibration constructs (patterns below): Synthetic;
                                      (5) named peptides: fig2c_named_entries.tsv (curated, with sources), else Unassigned.
Groups as in the published panel: Bacteria, Synthetic, Homo (genus Homo), Other Vertebrata, Archaea, Viridiplantae,
Other Mammalia, Other (other eukaryotes incl. Nematoda, and organisms outside these groups), Viruses, Fungi, Insecta.
Outputs: Fig2/Fig2c_thermostability.png and _labeled.png (donut of fig2_panels.py; colours of the published panel),
statistics/Fig2c_thermostability_counts.tsv, data/Fig2c_mega_entry_groups.tsv.gz, data/Fig2c_lookup_cache.json.
Usage: python fig2c_all_rows.py [--lookup-only]
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

B = Path("/path/to/project")
MEGA = B / "mega_scale_stability_dataset/Tsuboyama2023_Dataset1_20230416.csv"
S16 = B / "SI_2026/datasets/Dataset_S11_source_data_main_text_figures/Fig2c"
R = B / "updated_maintext_figure"
OUT, STATS, DATA = R / "Fig2", R / "statistics", R / "data"
CACHE = DATA / "Fig2c_lookup_cache.json"
NAMED = R / "scripts/fig2c_named_entries.tsv"
N_FIRE, N_OLD_MEGA = 53445, 1048575
COLORS = {"Bacteria": "#A8DAF6", "Synthetic": "#AC34F0", "Homo": "#F0AC34", "Other Vertebrata": "#ECA9BA",
          "Archaea": "#E3E035", "Viridiplantae": "#7AB94C", "Other Mammalia": "#E05D4F", "Other": "#AAABAB",
          "Viruses": "#675FA5", "Fungi": "#AB8B39", "Insecta": "#3C89B3"}
# NCBI lineage -> group, most specific first (as fig2_panels.py; Nematoda goes to Other, as in the published panel)
RANKED = [(32630, "Synthetic"), (9605, "Homo"), (40674, "Other Mammalia"), (7742, "Other Vertebrata"),
          (50557, "Insecta"), (33090, "Viridiplantae"), (4751, "Fungi"), (2, "Bacteria"), (2157, "Archaea"),
          (10239, "Viruses")]
OLD_GROUP = {"Others": "Other", "Nematoda": "Other"}
PREFIX = re.compile(r"^(set\d+|v2[^_]*)_")
UNIPROT = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:\.|$)")
PDB = re.compile(r"^[0-9][A-Za-z0-9]{3}$")
GENBANK = re.compile(r"^([A-Z]{3}\d{5})\.\d+-\d+$")
DESIGNED = [re.compile(p) for p in (r"^[EH]{2,6}$", r"^r\d+$", r"^(EA|XX|GG)\|run\d+$", r"^GSA[A-Z]*$",
                                     r"^(chymo|tryp|ladder|ruler\d*)$", r"^(NP|XP|AVSE)$", r"-folded$")]


def key_of(name):
    s = PREFIX.sub("", str(name).strip())
    if ".pdb" in s:
        s = s.split(".pdb", 1)[0]
    m = UNIPROT.match(s)
    if m:
        return m.group(1)
    m = GENBANK.match(s)                     # GenBank protein accession with a residue range: AMB18013.17-65
    if m:
        return m.group(1)
    s = s.split("_", 1)[0].strip()
    if s.startswith("PDB") and PDB.match(s[3:]):
        s = s[3:]
    if PDB.match(s):
        return s.upper()
    return s.split(".", 1)[0] if re.match(r"^ruler", s) else s


def group_of_lineage(ids):
    ids = set(int(i) for i in ids)
    for anc, grp in RANKED:
        if anc in ids:
            return grp
    return "Other"


def fetch_json(url, data=None, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as exc:                                  # noqa: BLE001
            if k == tries - 1:
                print("  failed", url[:80], exc, flush=True)
                return None
            time.sleep(2 + 3 * k)


def rcsb_lookup(ids, cache):
    q = ("query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id polymer_entities{rcsb_id entity_poly{"
         "rcsb_entity_polymer_type} rcsb_entity_source_organism{ncbi_taxonomy_id ncbi_scientific_name "
         "taxonomy_lineage{id}}}}}")
    todo = [i for i in ids if f"pdb:{i}" not in cache]
    for s in range(0, len(todo), 100):
        chunk = todo[s:s + 100]
        res = fetch_json("https://data.rcsb.org/graphql", json.dumps({"query": q, "variables": {"ids": chunk}}).encode())
        found = set()
        for e in ((res or {}).get("data") or {}).get("entries") or []:
            if e is None:
                continue
            found.add(e["rcsb_id"])
            ents = sorted(e.get("polymer_entities") or [], key=lambda x: int(x["rcsb_id"].split("_")[-1]))
            prot = [x for x in ents if (x.get("entity_poly") or {}).get("rcsb_entity_polymer_type") == "Protein"] or ents
            org = None
            for x in prot:
                for o in x.get("rcsb_entity_source_organism") or []:
                    if o.get("ncbi_taxonomy_id"):
                        org = o
                        break
                if org:
                    break
            if org is None:
                cache[f"pdb:{e['rcsb_id']}"] = {"organism": None, "taxid": None, "group": "Unassigned"}
            else:
                lin = [int(t["id"]) for t in org.get("taxonomy_lineage") or [] if t.get("id")] + [int(org["ncbi_taxonomy_id"])]
                cache[f"pdb:{e['rcsb_id']}"] = {"organism": org.get("ncbi_scientific_name"), "taxid": int(org["ncbi_taxonomy_id"]),
                                               "group": group_of_lineage(lin)}
        for i in chunk:
            if i not in found:
                cache[f"pdb:{i}"] = {"organism": None, "taxid": None, "group": "Unassigned", "note": "not found in RCSB"}
        print(f"  RCSB {min(s + 100, len(todo))}/{len(todo)}", flush=True)


def uniprot_lookup(accs, cache):
    for a in [x for x in accs if f"uniprot:{x}" not in cache]:
        res = fetch_json(f"https://rest.uniprot.org/uniprotkb/{a}.json?fields=organism")
        org = (res or {}).get("organism") or {}
        if org.get("taxonId"):
            lin = [int(org["taxonId"])]
            # the lineage of the REST entry holds names only; take the taxonomy record for its ancestors
            tx = fetch_json(f"https://rest.uniprot.org/taxonomy/{org['taxonId']}.json?fields=lineage")
            lin += [int(t["taxonId"]) for t in (tx or {}).get("lineage") or [] if t.get("taxonId")]
            cache[f"uniprot:{a}"] = {"organism": org.get("scientificName"), "taxid": int(org["taxonId"]),
                                    "group": group_of_lineage(lin)}
        else:
            cache[f"uniprot:{a}"] = {"organism": None, "taxid": None, "group": "Unassigned",
                                    "note": "obsolete or not found in UniProt"}


def donut(counts, out_name):
    """as fig2_panels.donut: sorted by share, white wedge edges and centre; unlabelled and labelled versions"""
    df = pd.DataFrame(list(counts.items()), columns=["Superkingdom", "Entry_Number"])
    df["percentage"] = df["Entry_Number"] / df["Entry_Number"].sum() * 100
    df = df.sort_values(by="percentage", ascending=False).reset_index(drop=True)
    color_list = [COLORS[s] for s in df["Superkingdom"]]
    for labeled in (False, True):
        fig, ax = plt.subplots(dpi=700)
        wedges, _ = ax.pie(df["percentage"], startangle=360, colors=color_list,
                           wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2))
        fig.gca().add_artist(plt.Circle((0, 0), 0.30, fc="white"))
        ax.axis("equal")
        if labeled:
            ax.legend(wedges, [f"{s} ({p:.1f}%)" for s, p in zip(df["Superkingdom"], df["percentage"])],
                      title="Superkingdoms", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
            plt.savefig(OUT / out_name.replace(".png", "_labeled.png"), dpi=700, bbox_inches="tight")
        else:
            plt.savefig(OUT / out_name, dpi=700)
        plt.close(fig)
    return df


def main():
    lookup_only = "--lookup-only" in sys.argv
    for d in (OUT, STATS, DATA):
        d.mkdir(parents=True, exist_ok=True)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    old = pd.read_csv(S16 / "firemega_complete_species.csv.gz", low_memory=False)
    assert len(old) == N_FIRE + N_OLD_MEGA
    fire = old.iloc[:N_FIRE]
    old_mega = old.iloc[N_FIRE:]
    mapping = old_mega.drop_duplicates("name").set_index("name").superkingdom.replace(OLD_GROUP)
    mapping = mapping.drop(index=[k for k in ("1", "3") if k in mapping.index])     # numbers, not entries
    mapping.index = [k.upper() if PDB.match(str(k)) else str(k) for k in mapping.index]
    mapping = mapping[~mapping.index.duplicated()]

    names = pd.read_csv(MEGA, usecols=["name"]).name
    assert len(names) == 1841285, len(names)
    keys = names.map(key_of)
    uniq = pd.Series(keys.unique())
    kind = pd.Series("mapped", index=uniq)
    kind[~uniq.isin(mapping.index).to_numpy()] = "unmapped"
    un = uniq[~uniq.isin(mapping.index)]
    pdb_ids = [k for k in un if PDB.match(k)]
    accs = [k for k in un if UNIPROT.match(k)]
    print(f"rows {len(names):,}; entries {len(uniq):,}; in the published mapping {int(uniq.isin(mapping.index).sum()):,}; "
          f"new PDB IDs {len(pdb_ids)}, UniProt accessions {len(accs)}", flush=True)
    rcsb_lookup(pdb_ids, cache)
    CACHE.write_text(json.dumps(cache, indent=0))
    uniprot_lookup(accs, cache)
    CACHE.write_text(json.dumps(cache, indent=0))

    named = pd.read_csv(NAMED, sep="\t") if NAMED.exists() else pd.DataFrame(columns=["entry", "group", "source"])
    named_map = dict(zip(named.entry.astype(str), named.group))
    group, how = {}, {}
    for k in uniq:
        if k in mapping.index:
            group[k], how[k] = mapping[k], "published mapping"
        elif f"pdb:{k}" in cache:
            group[k], how[k] = cache[f"pdb:{k}"]["group"], "RCSB source organism"
        elif f"uniprot:{k}" in cache:
            group[k], how[k] = cache[f"uniprot:{k}"]["group"], "UniProt organism"
        elif any(p.match(k) for p in DESIGNED):
            group[k], how[k] = "Synthetic", "designed or calibration construct"
        elif k in named_map:
            group[k], how[k] = named_map[k], "curated named entry"
        else:
            group[k], how[k] = "Unassigned", "no rule"
    rows = keys.map(group)
    # the first 1,048,575 rows keep their published groups, except the rows of the two entries read as numbers ('1', '3')
    pub = old_mega.superkingdom.replace(OLD_GROUP).to_numpy()
    bug = old_mega.name.astype(str).isin(["1", "3"]).to_numpy()
    first = rows.iloc[:N_OLD_MEGA].to_numpy().copy()
    changed = int((first[~bug] != pub[~bug]).sum())
    first[~bug] = pub[~bug]
    rows = pd.Series(list(first) + list(rows.iloc[N_OLD_MEGA:]), index=rows.index)
    print(f"first {N_OLD_MEGA:,} rows: published groups kept ({changed} rows where the parser alone would differ); "
          f"{int(bug.sum()):,} rows of entries read as numbers regrouped: "
          f"{pd.Series(first[bug]).value_counts().to_dict()}", flush=True)
    ent = pd.DataFrame({"entry": list(group), "group": [group[k] for k in group], "assigned_by": [how[k] for k in group]})
    ent["rows"] = ent.entry.map(keys.value_counts())
    ent["rows_in_first_1048575"] = ent.entry.map(keys.iloc[:N_OLD_MEGA].value_counts()).fillna(0).astype(int)
    ent.sort_values("rows", ascending=False).to_csv(DATA / "Fig2c_mega_entry_groups.tsv.gz", sep="\t", index=False,
                                                    compression="gzip")
    left = ent[ent.group.eq("Unassigned")].sort_values("rows", ascending=False)
    print(f"unassigned entries {len(left)}, rows {int(left.rows.sum()):,}", flush=True)
    print(left.head(60).to_string(index=False), flush=True)
    if lookup_only:
        return

    melt = pd.read_csv(S16 / "meltome_altas_with_organisms_species_superkindoms.csv.gz", usecols=["superkingdom"])
    parts = {"FireProtDB": fire.superkingdom.replace(OLD_GROUP), "mega-scale (all rows)": rows,
             "Meltome Atlas": melt.superkingdom.replace(OLD_GROUP)}
    table = pd.DataFrame({k: v.value_counts() for k, v in parts.items()}).fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    old_counts = pd.concat([fire.superkingdom, old_mega.superkingdom, melt.superkingdom]).replace(OLD_GROUP).value_counts()
    table["published (1,142,401 rows)"] = old_counts.reindex(table.index).fillna(0).astype(int)
    table["share (%)"] = 100 * table.total / table.total.sum()
    table["published share (%)"] = 100 * table["published (1,142,401 rows)"] / old_counts.sum()
    table = table.sort_values("total", ascending=False)
    table.to_csv(STATS / "Fig2c_thermostability_counts.tsv", sep="\t")
    print(table.round(2).to_string(), flush=True)
    plot = {g: int(n) for g, n in table.total.items() if g != "Unassigned" and n > 0}
    if table.total.get("Unassigned", 0):
        plot["Other"] = plot.get("Other", 0) + int(table.total["Unassigned"])      # unassigned entries shown in Other
    df = donut(plot, "Fig2c_thermostability.png")
    print(df.round(2).to_string(index=False), flush=True)
    json.dump({"rows_fireprotdb": int(len(fire)), "rows_mega_all": int(len(rows)), "rows_meltome": int(len(melt)),
               "rows_total": int(table.total.sum()), "unassigned_rows_in_other": int(table.total.get("Unassigned", 0)),
               "viridiplantae_share_percent": float(100 * plot["Viridiplantae"] / sum(plot.values()))},
              open(STATS / "Fig2c_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
