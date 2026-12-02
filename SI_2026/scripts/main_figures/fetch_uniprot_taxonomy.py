"""UniProtKB entry counts by taxonomy for main-text Fig. 2a (categories of the UniProt statistics page, 'taxonomic
origin'), from the UniProt REST API (X-Total-Results of a search with size=1; reviewed + unreviewed entries).
Categories of the figure (as in Fig2_Pie_chart.ipynb, July 2026): Bacteria, Archaea, Viruses, Fungi, Viridiplantae,
Insecta, Mammalia (Homo + other mammals), Other Vertebrata (Vertebrata - Mammalia), Other (eukaryotes outside these
groups, including Nematoda, plus entries outside the four superkingdoms).
Usage: python fetch_uniprot_taxonomy.py <out.json>"""
import datetime
import json
import sys
import time
import urllib.request

QUERIES = {"all": "*", "Archaea": "taxonomy_id:2157", "Bacteria": "taxonomy_id:2", "Eukaryota": "taxonomy_id:2759",
           "Viruses": "taxonomy_id:10239", "Fungi": "taxonomy_id:4751", "Homo": "taxonomy_id:9605",
           "Insecta": "taxonomy_id:50557", "Nematoda": "taxonomy_id:6231", "Mammalia": "taxonomy_id:40674",
           "Vertebrata": "taxonomy_id:7742", "Viridiplantae": "taxonomy_id:33090",
           "Viridiplantae (Swiss-Prot)": "taxonomy_id:33090 AND reviewed:true", "all (Swiss-Prot)": "reviewed:true"}
out = {"retrieved": datetime.datetime.now().isoformat(timespec="seconds"), "counts": {}, "queries": {}}
for name, q in QUERIES.items():
    url = "https://rest.uniprot.org/uniprotkb/search?size=1&fields=accession&query=" + urllib.parse.quote(q)
    with urllib.request.urlopen(url, timeout=120) as r:
        out["counts"][name] = int(r.headers["X-Total-Results"])
        out["release"] = r.headers.get("X-UniProt-Release")
        out["release_date"] = r.headers.get("X-UniProt-Release-Date")
    out["queries"][name] = url
    print(f"{name:28s} {out['counts'][name]:>14,}", flush=True)
    time.sleep(0.5)
c = out["counts"]
four = c["Archaea"] + c["Bacteria"] + c["Eukaryota"] + c["Viruses"]
euk_named = c["Fungi"] + c["Insecta"] + c["Nematoda"] + c["Vertebrata"] + c["Viridiplantae"]
out["figure"] = {"Bacteria": c["Bacteria"], "Archaea": c["Archaea"], "Viruses": c["Viruses"], "Fungi": c["Fungi"],
                 "Viridiplantae": c["Viridiplantae"], "Insecta": c["Insecta"], "Mammalia": c["Mammalia"],
                 "Other Vertebrata": c["Vertebrata"] - c["Mammalia"],
                 "Other": (c["Eukaryota"] - euk_named) + c["Nematoda"] + (c["all"] - four)}
out["figure_total"] = sum(out["figure"].values())
out["checks"] = {"sum of categories == all": out["figure_total"] == c["all"],
                 "outside the four superkingdoms": c["all"] - four}
print(json.dumps(out["figure"], indent=1), out["figure_total"], out["release"], out["release_date"], out["checks"])
json.dump(out, open(sys.argv[1], "w"), indent=1)
