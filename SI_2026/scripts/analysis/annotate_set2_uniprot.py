#!/usr/bin/env python3
"""Annotate all 3800 selected accessions via UniProt REST; quantify uncharacterized.

Pulls protein names, function comments, InterPro xrefs, annotation score, reviewed flag.
Classifies uncharacterized by name/function patterns (+ optional low annotation score).
Run on the cluster (needs outbound HTTPS).
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
SEL = ROOT / "campaign" / "selection_set2" / "selected_sequences.tsv"
DISORDER = ROOT / "campaign" / "figures" / "disorder_set2" / "sel3800_aiupred.tsv"
TAX = ROOT / "campaign" / "figures" / "genera_set2" / "selected_with_taxonomy.tsv"
OUT = ROOT / "campaign" / "figures" / "annotation_set2"
BATCH = 100
SLEEP = 0.35
FIELDS = ",".join([
    "accession",
    "id",
    "protein_name",
    "gene_names",
    "organism_name",
    "annotation_score",
    "protein_existence",
    "cc_function",
    "keyword",
    "xref_interpro",
    "reviewed",
    "length",
])

UNCHAR_NAME_RE = re.compile(
    r"(uncharacterized|hypothetical(\s+protein)?|unknown\s+function|"
    r"putative\s+uncharacterized|nameless\s+protein|"
    r"expressed\s+protein|predicted\s+protein|"
    r"^protein\s*$|uncharacterised)",
    re.I,
)
DUF_RE = re.compile(r"\bDUF\d+\b", re.I)


def load_selection() -> pd.DataFrame:
    if SEL.exists():
        table = pd.read_csv(SEL, sep="\t")
    elif DISORDER.exists():
        table = pd.read_csv(DISORDER, sep="\t")
    else:
        raise SystemExit(f"missing selection table: {SEL}")
    table = table.drop_duplicates("seq_id").copy()
    table["seq_id"] = table.seq_id.astype(str)
    if "representative_accession" in table.columns:
        table["accession"] = table.representative_accession.astype(str)
    elif "db_accession" in table.columns:
        table["accession"] = table.db_accession.astype(str)
    else:
        raise SystemExit("no accession column")
    if TAX.exists():
        tax = pd.read_csv(TAX, sep="\t")
        tax["seq_id"] = tax.seq_id.astype(str)
        cols = [c for c in ("seq_id", "organism", "genus", "species") if c in tax.columns]
        table = table.merge(tax[cols], on="seq_id", how="left", suffixes=("", "_tax"))
    if DISORDER.exists() and "mean_disorder" not in table.columns:
        dis = pd.read_csv(DISORDER, sep="\t")
        dis["seq_id"] = dis.seq_id.astype(str)
        keep = [c for c in ("seq_id", "mean_disorder", "frac_disordered") if c in dis.columns]
        table = table.merge(dis[keep], on="seq_id", how="left")
    return table.reset_index(drop=True)


def fetch_batch(accessions: list[str], retries: int = 5) -> pd.DataFrame:
    # UniProt accessions endpoint (TSV)
    q = urllib.parse.urlencode({
        "accessions": ",".join(accessions),
        "fields": FIELDS,
        "format": "tsv",
        "size": str(len(accessions)),
    })
    url = f"https://rest.uniprot.org/uniprotkb/accessions?{q}"
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "plant-protein-annotation/1.0 (research)"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            if not text.strip():
                return pd.DataFrame()
            from io import StringIO
            return pd.read_csv(StringIO(text), sep="\t")
        except urllib.error.HTTPError as exc:
            last_err = exc
            wait = SLEEP * (2 ** attempt) + 1.0
            print(f"HTTP {exc.code} batch size={len(accessions)} wait {wait:.1f}s", flush=True)
            time.sleep(wait)
        except Exception as exc:
            last_err = exc
            wait = SLEEP * (2 ** attempt) + 1.0
            print(f"ERR {exc} wait {wait:.1f}s", flush=True)
            time.sleep(wait)
    print(f"FAILED batch after retries: {last_err}", flush=True)
    return pd.DataFrame()


def primary_protein_name(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return ""
    # UniProt TSV protein_name often like: "RecName: Full=...;" or just FreeText
    s = raw.strip()
    m = re.search(r"Full=([^;{]+)", s)
    if m:
        return m.group(1).strip()
    m = re.search(r"Submitted name:\s*([^;{]+)", s)
    if m:
        return m.group(1).strip()
    # strip role prefixes
    s = re.sub(r"^(RecName:|SubName:|AltName:)\s*", "", s)
    s = re.sub(r"Full=", "", s)
    return s.split(";")[0].strip()


def classify_row(name: str, function: str, keywords: str, interpro: str,
                 annotation_score, reviewed) -> dict:
    name = name or ""
    function = function if isinstance(function, str) else ""
    keywords = keywords if isinstance(keywords, str) else ""
    interpro = interpro if isinstance(interpro, str) else ""

    name_unchar = bool(UNCHAR_NAME_RE.search(name)) or name == ""
    has_function_text = bool(function.strip()) and not UNCHAR_NAME_RE.search(function)
    has_interpro = bool(interpro.strip()) and interpro.lower() not in ("", "nan")
    interpro_ids = [x for x in re.findall(r"IPR\d+", interpro)]
    has_duf = bool(DUF_RE.search(name) or DUF_RE.search(interpro) or DUF_RE.search(keywords))
    try:
        ann = float(annotation_score)
    except (TypeError, ValueError):
        ann = np.nan
    is_reviewed = str(reviewed).strip().lower() in ("true", "reviewed", "yes", "1")

    # Primary label: uncharacterized by name (standard UniProt wording)
    uncharacterized = name_unchar and not has_function_text
    # Broader "poorly characterized": uncharacterized OR only DUF OR no InterPro+no function
    poorly_characterized = (
        uncharacterized
        or (has_duf and not has_function_text)
        or (not has_interpro and not has_function_text and (np.isnan(ann) or ann <= 2))
    )

    return {
        "protein_name_primary": name,
        "name_uncharacterized": int(name_unchar),
        "has_function_cc": int(has_function_text),
        "has_interpro": int(has_interpro),
        "n_interpro": len(interpro_ids),
        "has_duf": int(has_duf),
        "annotation_score_num": ann,
        "is_reviewed": int(is_reviewed),
        "uncharacterized": int(uncharacterized),
        "poorly_characterized": int(poorly_characterized),
    }


def plot_summary(summary: dict, by_genus: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    # overall bars
    ax = axes[0]
    labels = [
        "Uncharacterized\n(name)",
        "Poorly\ncharacterized",
        "Has InterPro",
        "Has function CC",
        "Reviewed\n(Swiss-Prot)",
    ]
    vals = [
        summary["frac_uncharacterized"],
        summary["frac_poorly_characterized"],
        summary["frac_has_interpro"],
        summary["frac_has_function_cc"],
        summary["frac_reviewed"],
    ]
    colors = ["#D55E00", "#E69F00", "#0072B2", "#009E73", "#CC79A7"]
    ax.bar(labels, [100 * v for v in vals], color=colors, edgecolor="white", width=0.7)
    ax.set_ylabel("% of 3800 selection")
    ax.set_ylim(0, 100)
    ax.set_title(f"Annotation status (n={summary['n_annotated']:,} / {summary['n_selection']:,})")
    for i, v in enumerate(vals):
        ax.text(i, 100 * v + 1.5, f"{100*v:.1f}%", ha="center", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # by genus
    ax = axes[1]
    if len(by_genus):
        g = by_genus.sort_values("frac_uncharacterized", ascending=True)
        ax.barh(g.genus.astype(str), 100 * g.frac_uncharacterized,
                color="#D55E00", edgecolor="white", height=0.7, label="Uncharacterized")
        ax.barh(g.genus.astype(str), 100 * g.frac_poorly_characterized,
                left=0, color="#E69F00", alpha=0.35, edgecolor="none",
                height=0.7, label="Poorly char. (overlap)")
        ax.set_xlabel("% uncharacterized (by protein name)")
        ax.set_title("By genus")
        ax.set_xlim(0, 100)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(out / "annotation_overview.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "annotation_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = load_selection()
    accs = sorted(set(table.accession.astype(str)))
    print(f"selection rows={len(table)} unique_accessions={len(accs)}", flush=True)

    cache = OUT / "uniprot_raw_cache.tsv"
    rows = []
    if cache.exists():
        cached = pd.read_csv(cache, sep="\t")
        have = set(cached["Entry"].astype(str)) if "Entry" in cached.columns else set()
        # UniProt TSV may use Entry as accession column
        print(f"cache hits {len(have)}", flush=True)
    else:
        cached = pd.DataFrame()
        have = set()

    todo = [a for a in accs if a not in have]
    print(f"to fetch {len(todo)}", flush=True)
    fetched = []
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        print(f"fetch {i+1}-{i+len(batch)} / {len(todo)}", flush=True)
        df = fetch_batch(batch)
        if len(df):
            fetched.append(df)
            # incremental cache
            part = pd.concat([cached] + fetched, ignore_index=True) if len(cached) or fetched else df
            # normalize accession column name
            if "Entry" not in part.columns and "accession" in part.columns:
                part = part.rename(columns={"accession": "Entry"})
            part.to_csv(cache, sep="\t", index=False)
        time.sleep(SLEEP)

    if fetched:
        raw = pd.concat(([cached] if len(cached) else []) + fetched, ignore_index=True)
    else:
        raw = cached
    if not len(raw):
        raise SystemExit("no UniProt rows returned")

    # standardize columns
    colmap = {
        "Entry": "accession",
        "Entry Name": "entry_name",
        "Protein names": "protein_name",
        "Gene Names": "gene_names",
        "Organism": "organism_uniprot",
        "Annotation": "annotation_score",
        "Protein existence": "protein_existence",
        "Function [CC]": "cc_function",
        "Keywords": "keyword",
        "InterPro": "xref_interpro",
        "Reviewed": "reviewed",
        "Length": "length_uniprot",
    }
    raw = raw.rename(columns={k: v for k, v in colmap.items() if k in raw.columns})
    if "accession" not in raw.columns:
        raise SystemExit(f"unexpected columns: {list(raw.columns)}")
    raw["accession"] = raw.accession.astype(str)
    raw = raw.drop_duplicates("accession", keep="first")
    raw.to_csv(OUT / "uniprot_raw.tsv", sep="\t", index=False)
    print(f"uniprot rows {len(raw)}", flush=True)

    # classify
    class_rows = []
    for _, r in raw.iterrows():
        pname = primary_protein_name(r.get("protein_name", ""))
        flags = classify_row(
            pname,
            r.get("cc_function", ""),
            r.get("keyword", ""),
            r.get("xref_interpro", ""),
            r.get("annotation_score", np.nan),
            r.get("reviewed", ""),
        )
        flags["accession"] = r.accession
        flags["protein_name_raw"] = r.get("protein_name", "")
        flags["gene_names"] = r.get("gene_names", "")
        flags["cc_function"] = r.get("cc_function", "")
        flags["xref_interpro"] = r.get("xref_interpro", "")
        flags["keyword"] = r.get("keyword", "")
        flags["protein_existence"] = r.get("protein_existence", "")
        flags["reviewed_raw"] = r.get("reviewed", "")
        class_rows.append(flags)
    anno = pd.DataFrame(class_rows)

    merged = table.merge(anno, on="accession", how="left")
    merged["uniprot_found"] = merged.uncharacterized.notna().astype(int)
    # missing UniProt → count as uncharacterized for reporting? mark separately
    missing = merged.uniprot_found.eq(0)
    merged.loc[missing, "uncharacterized"] = 1
    merged.loc[missing, "poorly_characterized"] = 1
    merged.loc[missing, "name_uncharacterized"] = 1
    merged.loc[missing, "protein_name_primary"] = "NOT_FOUND_IN_UNIPROT"

    merged.to_csv(OUT / "selection_set2_annotated.tsv", sep="\t", index=False)

    n = len(merged)
    n_found = int(merged.uniprot_found.sum())
    summary = {
        "n_selection": n,
        "n_unique_accessions": len(accs),
        "n_annotated": n_found,
        "n_not_found": int(n - n_found),
        "n_uncharacterized": int(merged.uncharacterized.sum()),
        "frac_uncharacterized": float(merged.uncharacterized.mean()),
        "n_poorly_characterized": int(merged.poorly_characterized.sum()),
        "frac_poorly_characterized": float(merged.poorly_characterized.mean()),
        "n_has_interpro": int(merged.has_interpro.fillna(0).sum()),
        "frac_has_interpro": float(merged.has_interpro.fillna(0).mean()),
        "n_has_function_cc": int(merged.has_function_cc.fillna(0).sum()),
        "frac_has_function_cc": float(merged.has_function_cc.fillna(0).mean()),
        "n_has_duf": int(merged.has_duf.fillna(0).sum()),
        "frac_has_duf": float(merged.has_duf.fillna(0).mean()),
        "n_reviewed": int(merged.is_reviewed.fillna(0).sum()),
        "frac_reviewed": float(merged.is_reviewed.fillna(0).mean()),
        "median_annotation_score": float(pd.to_numeric(merged.annotation_score_num, errors="coerce").median()),
        "definition": {
            "uncharacterized": "protein name matches Uncharacterized/Hypothetical/Unknown function (or UniProt miss) and no usable Function CC",
            "poorly_characterized": "uncharacterized OR DUF-only without Function CC OR (no InterPro & no Function & annotation_score<=2)",
        },
    }
    (OUT / "annotation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # by genus
    if "genus" in merged.columns:
        rows = []
        for g, sub in merged.groupby(merged.genus.fillna("unknown")):
            rows.append({
                "genus": g,
                "n": len(sub),
                "frac_uncharacterized": float(sub.uncharacterized.mean()),
                "frac_poorly_characterized": float(sub.poorly_characterized.mean()),
                "frac_has_interpro": float(sub.has_interpro.fillna(0).mean()),
                "frac_reviewed": float(sub.is_reviewed.fillna(0).mean()),
            })
        by_genus = pd.DataFrame(rows).sort_values("n", ascending=False)
        by_genus.to_csv(OUT / "annotation_by_genus.tsv", sep="\t", index=False)
    else:
        by_genus = pd.DataFrame()

    # name pattern counts
    names = merged.protein_name_primary.fillna("").astype(str)
    pattern_counts = {
        "Uncharacterized": int(names.str.contains(r"uncharacteri[sz]ed", case=False, regex=True).sum()),
        "Hypothetical": int(names.str.contains(r"hypothetical", case=False, regex=True).sum()),
        "DUF": int(merged.has_duf.fillna(0).sum()),
        "Other named": int((merged.uncharacterized.eq(0)).sum()),
    }
    pd.DataFrame([{"pattern": k, "n": v, "frac": v / n} for k, v in pattern_counts.items()]).to_csv(
        OUT / "name_pattern_counts.tsv", sep="\t", index=False)

    plot_summary(summary, by_genus.head(12) if len(by_genus) else by_genus, OUT)

    # also annotate the 21 cluster reps if present
    reps = ROOT / "campaign" / "dr" / "hdbscan_set2_not_used" / "cluster_representatives_best.tsv"
    if reps.exists():
        rt = pd.read_csv(reps, sep="\t")
        rt["accession"] = rt.uniprot_accession.astype(str)
        rt = rt.merge(anno, on="accession", how="left")
        rt.to_csv(OUT / "cluster21_reps_annotated.tsv", sep="\t", index=False)
        print(
            f"cluster21 reps uncharacterized "
            f"{rt.uncharacterized.fillna(1).mean():.3f} ({int(rt.uncharacterized.fillna(1).sum())}/{len(rt)})",
            flush=True,
        )

    print(json.dumps(summary, indent=2), flush=True)
    (OUT / "ANNOTATION_3800_DONE").write_text("ok\n")
    print("ANNOTATION_3800_DONE", flush=True)


if __name__ == "__main__":
    main()
