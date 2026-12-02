#!/usr/bin/env python3
"""Parse hmmscan --domtblout for sel3800; summarize Pfam domain coverage."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/path/to/cluster/redo_PDB/ESM_embedding/template_v6")
OUT = ROOT / "campaign" / "figures" / "pfam_set2"
DOMTBL = OUT / "selected_pfam.domtblout"
ANN = ROOT / "campaign" / "figures" / "annotation_set2" / "selection_set2_annotated.tsv"
CL21 = (
    ROOT
    / "campaign"
    / "dr"
    / "hdbscan_set2_not_used"
    / "cluster_representatives_best.tsv"
)
FASTA = ROOT / "campaign" / "set2" / "selected_set2.fasta"


def parse_domtblout(path: Path) -> pd.DataFrame:
    rows = []
    with path.open() as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 23:
                continue
            rows.append(
                {
                    "target_name": p[0],
                    "accession": p[1],  # PFxxxxx.y
                    "tlen": int(p[2]),
                    "query_name": p[3],
                    "qlen": int(p[5]),
                    "full_evalue": float(p[6]),
                    "full_score": float(p[7]),
                    "dom_evalue": float(p[12]),
                    "dom_score": float(p[13]),
                    "hmm_from": int(p[15]),
                    "hmm_to": int(p[16]),
                    "ali_from": int(p[17]),
                    "ali_to": int(p[18]),
                    "env_from": int(p[19]),
                    "env_to": int(p[20]),
                    "acc": float(p[21]),
                    "description": " ".join(p[22:]),
                }
            )
    return pd.DataFrame(rows)


def fasta_ids(path: Path) -> list[str]:
    ids = []
    with path.open() as f:
        for line in f:
            if line.startswith(">"):
                ids.append(line[1:].strip().split()[0])
    return ids


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ids = fasta_ids(FASTA)
    hits = parse_domtblout(DOMTBL)
    if hits.empty:
        raise SystemExit(f"no hits parsed from {DOMTBL}")

    # Prefer gathering-threshold significant hits already filtered by --cut_ga
    hits["pfam_id"] = hits["accession"].str.replace(r"\.\d+$", "", regex=True)
    hits["is_duf"] = hits["target_name"].str.contains(r"^DUF\d+|DUF\d+", case=False, regex=True) | hits[
        "description"
    ].str.contains(r"\bDUF\d+\b|domain of unknown function", case=False, regex=True, na=False)

    # Best domain hit per query (lowest domain e-value)
    best = hits.sort_values(["query_name", "dom_evalue"]).groupby("query_name", as_index=False).first()
    per_q = (
        hits.groupby("query_name")
        .agg(
            n_domain_hits=("target_name", "size"),
            n_unique_pfam=("pfam_id", "nunique"),
            n_duf_hits=("is_duf", "sum"),
            best_pfam=("pfam_id", "first"),
            best_name=("target_name", "first"),
            best_desc=("description", "first"),
            best_dom_e=("dom_evalue", "min"),
            best_full_e=("full_evalue", "min"),
        )
        .reset_index()
    )
    # fix best_* after aggregation — recompute from best row
    best_map = best.set_index("query_name")
    per_q["best_pfam"] = per_q["query_name"].map(best_map["pfam_id"])
    per_q["best_name"] = per_q["query_name"].map(best_map["target_name"])
    per_q["best_desc"] = per_q["query_name"].map(best_map["description"])
    per_q["best_dom_e"] = per_q["query_name"].map(best_map["dom_evalue"])
    per_q["best_full_e"] = per_q["query_name"].map(best_map["full_evalue"])
    per_q["has_duf"] = (per_q["n_duf_hits"] > 0).astype(int)

    all_df = pd.DataFrame({"seq_id": ids})
    merged = all_df.merge(per_q, left_on="seq_id", right_on="query_name", how="left")
    merged["has_pfam"] = merged["n_unique_pfam"].fillna(0).astype(int).gt(0).astype(int)
    merged["n_unique_pfam"] = merged["n_unique_pfam"].fillna(0).astype(int)
    merged["n_domain_hits"] = merged["n_domain_hits"].fillna(0).astype(int)
    merged["has_duf"] = merged["has_duf"].fillna(0).astype(int)

    if ANN.exists():
        ann = pd.read_csv(ANN, sep="\t")
        keep = [
            c
            for c in [
                "seq_id",
                "accession",
                "organism",
                "genus",
                "protein_name_primary",
                "uncharacterized",
                "poorly_characterized",
                "has_interpro",
                "has_function_cc",
                "annotation_score_num",
                "mean_disorder",
                "plddt",
            ]
            if c in ann.columns
        ]
        merged = merged.merge(ann[keep], on="seq_id", how="left")

    out_tsv = OUT / "selection_set2_pfam.tsv"
    merged.to_csv(out_tsv, sep="\t", index=False)
    hits.to_csv(OUT / "selection_set2_pfam_all_hits.tsv", sep="\t", index=False)

    n = len(merged)
    summary = {
        "n_sequences": n,
        "n_with_pfam": int(merged["has_pfam"].sum()),
        "frac_with_pfam": float(merged["has_pfam"].mean()),
        "n_without_pfam": int((merged["has_pfam"] == 0).sum()),
        "frac_without_pfam": float((merged["has_pfam"] == 0).mean()),
        "n_with_duf": int(merged["has_duf"].sum()),
        "frac_with_duf": float(merged["has_duf"].mean()),
        "median_n_unique_pfam_among_hits": float(
            merged.loc[merged.has_pfam == 1, "n_unique_pfam"].median()
        )
        if merged["has_pfam"].any()
        else 0.0,
        "n_unique_pfam_models_hit": int(hits["pfam_id"].nunique()),
    }
    if "has_interpro" in merged.columns:
        summary["frac_no_pfam_and_no_interpro"] = float(
            ((merged.has_pfam == 0) & (merged.has_interpro.fillna(0) == 0)).mean()
        )
        summary["frac_pfam_but_no_interpro"] = float(
            ((merged.has_pfam == 1) & (merged.has_interpro.fillna(0) == 0)).mean()
        )
        summary["frac_interpro_but_no_pfam"] = float(
            ((merged.has_pfam == 0) & (merged.has_interpro.fillna(0) == 1)).mean()
        )
    if "uncharacterized" in merged.columns:
        sub = merged[merged.uncharacterized == 1]
        summary["among_name_uncharacterized_frac_with_pfam"] = (
            float(sub.has_pfam.mean()) if len(sub) else None
        )
    if "poorly_characterized" in merged.columns:
        sub = merged[merged.poorly_characterized == 1]
        summary["among_poorly_characterized_frac_with_pfam"] = (
            float(sub.has_pfam.mean()) if len(sub) else None
        )

    # Top Pfam families by # sequences hit (unique queries)
    top = (
        hits.groupby(["pfam_id", "target_name", "description"])["query_name"]
        .nunique()
        .reset_index(name="n_sequences")
        .sort_values("n_sequences", ascending=False)
    )
    top.head(50).to_csv(OUT / "top50_pfam_families.tsv", sep="\t", index=False)
    summary["top10_pfam"] = top.head(10).to_dict(orient="records")

    if "genus" in merged.columns:
        by_g = (
            merged.groupby("genus")
            .agg(
                n=("seq_id", "size"),
                frac_with_pfam=("has_pfam", "mean"),
                frac_with_duf=("has_duf", "mean"),
                frac_without_pfam=("has_pfam", lambda s: 1.0 - s.mean()),
            )
            .reset_index()
            .sort_values("n", ascending=False)
        )
        by_g.to_csv(OUT / "pfam_by_genus.tsv", sep="\t", index=False)

    # Cluster-21 reps if available
    if CL21.exists():
        reps = pd.read_csv(CL21, sep="\t")
        sid_col = "seq_id" if "seq_id" in reps.columns else None
        if sid_col:
            r = reps.merge(merged, on="seq_id", how="left", suffixes=("", "_pfam"))
            r.to_csv(OUT / "cluster21_reps_pfam.tsv", sep="\t", index=False)
            summary["cluster21_n"] = int(len(r))
            summary["cluster21_n_with_pfam"] = int(r["has_pfam"].fillna(0).sum())
            summary["cluster21_frac_with_pfam"] = float(r["has_pfam"].fillna(0).mean())

    (OUT / "pfam_summary.json").write_text(json.dumps(summary, indent=2))

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].bar(
        ["with Pfam", "no Pfam"],
        [summary["n_with_pfam"], summary["n_without_pfam"]],
        color=["#0072B2", "#999999"],
    )
    axes[0].set_ylabel("# sequences")
    axes[0].set_title(f"Pfam GA hits (n={n})")
    for i, v in enumerate([summary["n_with_pfam"], summary["n_without_pfam"]]):
        axes[0].text(i, v + max(n * 0.01, 5), f"{v}\n({100*v/n:.1f}%)", ha="center", va="bottom", fontsize=8)

    top20 = top.head(20).iloc[::-1]
    axes[1].barh(top20["target_name"], top20["n_sequences"], color="#009E73")
    axes[1].set_xlabel("# sequences")
    axes[1].set_title("Top 20 Pfam families")
    axes[1].tick_params(axis="y", labelsize=7)

    if "has_interpro" in merged.columns:
        ct = pd.crosstab(
            merged["has_pfam"].map({0: "no Pfam", 1: "Pfam"}),
            merged["has_interpro"].fillna(0).astype(int).map({0: "no InterPro", 1: "InterPro"}),
        )
        im = axes[2].imshow(ct.values, cmap="Blues")
        axes[2].set_xticks(range(ct.shape[1]))
        axes[2].set_yticks(range(ct.shape[0]))
        axes[2].set_xticklabels(ct.columns)
        axes[2].set_yticklabels(ct.index)
        axes[2].set_title("Pfam vs UniProt InterPro")
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                axes[2].text(j, i, str(ct.values[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=axes[2], fraction=0.046)
    else:
        axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(OUT / "pfam_overview.png", dpi=160)
    fig.savefig(OUT / "pfam_overview.pdf")
    plt.close(fig)

    done = OUT / "PFAM_3800_DONE"
    done.write_text("ok\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_tsv}")


if __name__ == "__main__":
    main()
