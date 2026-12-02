#!/usr/bin/env python3
"""Dataset S12 folder FigS14 for sel3800 (selected against the baseline template pool).

Copies, unchanged, the outputs of the cluster runs for sel3800 (hdbscan_sel3800_clean_K200.py,
plot_dr_diversity_umap_opt.py, compare_dr_diversity_3800_pdb3825.py, each run on the 3,800 sequences of sel3800):
  HDBSCAN clusters on the UMAP of sel3800 (best K in the window 0-200)  -> hdbscan_on_umap2_..._K{K}_..._clusters.tsv
  joint UMAP of pdb3825 and sel3800 with NN1 distances                  -> joint_umap_nn1_pdb3825_sel3800.tsv
  the 15 diversity measures and which set is more diverse on each       -> diversity_metrics_sel3800_pdb3825.tsv,
                                                                           diversity_metric_winners.tsv
The pdb3825 map (K = 97) does not depend on the selection and is kept. Earlier sel3800 files are moved to
<backup dir>/FigS14 first.
Usage: python set2_s17_figS14_files.py <campaign folder> <Dataset_S12 dir> <backup dir>
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

camp, s17, backup = (Path(p) for p in sys.argv[1:4])
dest = s17 / "FigS14"
hdb = camp / "dr" / "set2" / "hdbscan_clean_K0_200"
summary = json.loads((hdb / "hdbscan_summary.json").read_text())
best = summary["best"]
k = summary["chosen_K"]
tag = (f"hdbscan_on_umap2_nn30_md0.45_K{k}_best_mcs{best['min_cluster_size']}_ms{best['min_samples']}"
       f"_eps{best['epsilon']}_{best['cluster_selection_method']}_clusters.tsv")
div = camp / "figures" / "dr_diversity_set2_vs_pdb3825"
copies = {hdb / tag: dest / tag,
          div / "joint_umap_shared_params_coords.tsv": dest / "joint_umap_nn1_pdb3825_sel3800.tsv",
          div / "diversity_summary.tsv": dest / "diversity_metrics_sel3800_pdb3825.tsv",
          div / "metric_winners.tsv": dest / "diversity_metric_winners.tsv"}
old_maps = [p for p in dest.glob("hdbscan_on_umap2_*_leaf_clusters.tsv")]
(backup / "FigS14").mkdir(parents=True, exist_ok=True)
for p in old_maps + [dest / "joint_umap_nn1_pdb3825_sel3800.tsv", dest / "diversity_metrics_sel3800_pdb3825.tsv",
                     dest / "diversity_metric_winners.tsv"]:
    if p.exists() and not (backup / "FigS14" / p.name).exists():
        shutil.copy2(p, backup / "FigS14" / p.name)
for p in old_maps:
    p.unlink()
for src, dst in copies.items():
    shutil.copyfile(src, dst)
    assert hashlib.md5(src.read_bytes()).hexdigest() == hashlib.md5(dst.read_bytes()).hexdigest()
    print(f"{src.name} -> {dst.name}")
print(f"sel3800 map: K = {k} (score {best['score']:.3f}, silhouette {best['silhouette']:.3f}, "
      f"noise {best['frac_noise']:.1%}); runner-up K = {summary['alt']['n_clusters']}")
print(sorted(p.name for p in dest.iterdir()))
