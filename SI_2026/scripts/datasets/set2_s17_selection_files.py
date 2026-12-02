#!/usr/bin/env python3
"""Dataset S12 files of the revised sel3800 (chosen against the baseline template pool), from the outputs of
set2_selection_states.py (campaign/set2). Old files are copied to a backup folder before they are replaced.

  FigS12/sel3800_rounds_0_and_37.tsv.gz  round, pool_position (position in that round's candidate pool), seq_id,
                                         d_nearest_library (to the baseline template pool plus the proteins selected in
                                         earlier rounds), d_average_homolog (mean distance to the other candidates still
                                         in the pool), selected_this_round
  FigS12/selected_accessions_sel3800.tsv the 3,800 selected sequences, one row per accession
  FigS13/evaluation_distances.parquet    the 175,796 candidates never selected: pool_position, seq_id, base_3800 (to the
                                         baseline template pool), real_3800 (+ pdb3825 = September 2026 PDB), ai_3800
                                         (+ the 3,800), d_average_homolog (full candidate pool, 179,596),
                                         d_average_homolog_after (candidate pool after the 3,800 left it, 175,796)
  FigS13/davg_change.tsv.gz              seq_id, d_avg, d_avg_without_sel3800, change_sel3800
  FigS13/davg_change_summary.json, FigS13/real_vs_ai_metrics.tsv, FigS13/summary.json
Usage: python set2_s17_selection_files.py <campaign/set2 results dir> <SI_2026 dir>"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES, SI = Path(sys.argv[1]), Path(sys.argv[2])
S17 = SI / "datasets/Dataset_S12_source_data_SI_figures"
BK = SI / "source/superseded/datasets_before_set2_20261114/Dataset_S12_source_data_SI_figures"


def backup(rel):
    src, dst = S17 / rel, BK / rel
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


for rel in ("FigS12/sel3800_rounds_0_and_37.tsv.gz", "FigS12/selected_accessions_sel3800.tsv",
            "FigS13/evaluation_distances.parquet", "FigS13/davg_change.tsv.gz", "FigS13/davg_change_summary.json",
            "FigS13/real_vs_ai_metrics.tsv", "FigS13/summary.json"):
    backup(rel)

cand = pd.read_csv(RES / "candidates.tsv.gz", sep="\t", dtype={"seq_id": str})
z = np.load(RES / "rounds.npz")
parts = []
for r in (0, 37):
    slots = z[f"slots_r{r}"]
    parts.append(pd.DataFrame({"round": r, "pool_position": np.arange(len(slots)),
                               "seq_id": cand.seq_id.to_numpy()[slots],
                               "d_nearest_library": z[f"d_min_r{r}"], "d_average_homolog": z[f"d_avg_r{r}"],
                               "selected_this_round": z[f"picked_r{r}"].astype(bool)}))
rounds = pd.concat(parts, ignore_index=True)
assert rounds.groupby("round").selected_this_round.sum().tolist() == [100, 100]
rounds.to_csv(S17 / "FigS12/sel3800_rounds_0_and_37.tsv.gz", sep="\t", index=False, compression="gzip",
              float_format="%.6g")
shutil.copy2(RES / "selected_accessions.tsv", S17 / "FigS12/selected_accessions_sel3800.tsv")

ev = pd.read_parquet(RES / "evaluation.parquet")
assert len(ev) == 175796
out = pd.DataFrame({"pool_position": ev.pool_position, "seq_id": ev.seq_id, "base_3800": ev.base,
                    "real_3800": ev.real, "ai_3800": ev.ai, "d_average_homolog": ev.d_avg_full,
                    "d_average_homolog_after": ev.d_avg_after})
out.to_parquet(S17 / "FigS13/evaluation_distances.parquet", index=False)
ch = pd.DataFrame({"seq_id": ev.seq_id, "d_avg": ev.d_avg_full, "d_avg_without_sel3800": ev.d_avg_after,
                   "change_sel3800": ev.d_avg_after - ev.d_avg_full})
ch.to_csv(S17 / "FigS13/davg_change.tsv.gz", sep="\t", index=False, compression="gzip", float_format="%.6g")
c = ch.change_sel3800.to_numpy(float)
(S17 / "FigS13/davg_change_summary.json").write_text(json.dumps({
    "candidates": int(len(ch)), "candidate_pool": 179596, "removed": 3800,
    "median_d_avg_full_pool": float(ch.d_avg.median()), "median_d_avg_after": float(ch.d_avg_without_sel3800.median()),
    "median_change": float(np.median(c)), "min_change": float(c.min()), "max_change": float(c.max()),
    "share_decreased": float((c < 0).mean()), "share_increased": float((c > 0).mean())}, indent=1))


def metrics(label, base, x):
    gain = base - x
    return {"arm": label, "n": int(len(base)), "mean_dist": float(x.mean()), "median_dist": float(np.median(x)),
            "frac_closer": float((gain > 1e-4).mean()), "frac_closer_by_0.1": float((gain >= 0.1).mean()),
            "frac_closer_by_0.5": float((gain >= 0.5).mean()), "frac_closer_by_1.0": float((gain >= 1.0).mean()),
            "median_gain_if_closer": float(np.median(gain[gain > 1e-4])) if (gain > 1e-4).any() else 0.0,
            "mean_gain": float(gain.mean()), "frac_within_1.9": float((x < 1.9).mean())}


rows = []
for grp, sub in [("", ev)] + list(ev.groupby("genus_group")):
    b = sub.base.to_numpy(float)
    for label, col in (("baseline", "base"), ("real: + 3,825 pdb3825 sequences (September 2026 PDB)", "real"),
                       ("AI: + 3,800 selected on the baseline template pool (sel3800)", "ai")):
        rows.append({"group": grp or "all", **metrics(label, b, sub[col].to_numpy(float))})
pd.DataFrame(rows).to_csv(S17 / "FigS13/real_vs_ai_metrics.tsv", sep="\t", index=False)
check = json.loads((RES / "check.json").read_text())
(S17 / "FigS13/summary.json").write_text(json.dumps({"n_eval": int(len(ev)), "selection_reproduction": check,
                                                     "near_identical_lt_0.05": {k: int((ev[k] < 0.05).sum())
                                                                                for k in ("base", "real", "ai")}},
                                                    indent=1))
print("written:", rounds.shape, len(out), json.loads((S17 / "FigS13/davg_change_summary.json").read_text()))
