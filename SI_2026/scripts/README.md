# Scripts

The Python scripts that built the datasets, drew the figures and computed the statistics of the Supporting
Information, as they were run (on a workstation, an analysis server and a computing cluster). File paths at the top of
each script are placeholders for the folders of the original analysis (`/path/to/project`, `/path/to/home`,
`/path/to/server_data`, `/path/to/cluster`, `/path/to/scratch`); set them to the local folders to run a script. The
scripts of a folder import each other by name, so keep each folder together.

Figure, table and section numbers below are those of the current SI. Some script names and the folders of Dataset S12
keep the figure numbers of an earlier draft of the SI (for example `figS13_average_homolog_distance.py` draws Fig. S11 from folder
FigS13); `datasets/Dataset_S12_source_data_SI_figures/README.txt` maps every folder to the current figures.

Modules shared by the scripts of `search/` and `analysis/` (`select_plants`, `compute_distances`, `plant_library_distances`,
`family_metrics`) are in `analysis/`; add that folder to the Python path to run the scripts of `search/`.

`fig1_stats.py`, `fig1hk_v6.py`, `orig_fig1b_why.py`, `af2style_neff_stats.py`, `neff_two_peaks.py`, `t11_check.py`,
`t11_check4.py`, `jsd_grid.py` and `genera_verify.py` also use the whole-alignment Neff columns (`neff`, `neff_per_len`)
that were removed from the datasets on 13 November 2026; to rerun them, use the earlier Datasets in the history of this
repository.

## analysis/ (figures and statistics)

| Script | Purpose |
|---|---|
| `si_pnas_server.py` | SI figures drawn on the analysis server (Figs. S2-S4, S8 and S9, and the AFDB v6 group comparison of an earlier draft, now main-text Fig. 1a) |
| `si_pnas_cluster.py` | SI figures drawn on the cluster (Figs. S5, S6 and S13-S16) |
| `si_pnas_local.py` | SI figures drawn on the workstation (Figs. S1, S7 composite, S18, S19 and S20, and the earlier four-panel version of Fig. S12) |
| `annotation_pfam_names.py` | InterPro names of the Pfam families of Fig. S20 |
| `plot_neff_sets.py` | Fig. S17 and Table S30, alignment depth of the compared protein sets |
| `fetch_af2style_neff.py` | AF2-style Neff of the OpenProteinSet alignments (per column, median across columns; needs torch and a GPU) |
| `af2style_neff_stats.py` | statistics of AF2-style Neff by group and plant proteome |
| `af2style_neff_length_stats.py` | statistics of Neff/length (Tables S9-S11, S22 and S23) |
| `figS4_msa_1x3.py` | Fig. S4, global pLDDT versus the number of sequences in the MSA, Neff and Neff/length |
| `figS8_published_ages_9species.py` | Fig. S8, published gene ages of nine species |
| `table_s19_human.py` | human rows of Table S19 and Dataset S9 |
| `two_peaks_server.py` | column coverage of the alignments, and the three OpenProteinSet alignments of the same PDB chains (used by neff_two_peaks.py) |
| `neff_two_peaks.py` | why Neff and AF2-style Neff have two peaks (see the legend of SI Fig. S4); tables in `statistics/neff_two_peaks/` |
| `maintext_fig1_species_tests.py` | Kruskal-Wallis and Dunn's tests of main-text Fig. 1 (four plant proteomes versus *E. coli*, *S. cerevisiae* and *H. sapiens*: closest-template distance, AF2-style Neff per residue, global pLDDT); table in `statistics/main_text_fig1/` |
| `figS11_S13_candidate_pool.py` | Fig. S10 (candidate pool and selection rounds; option `s10ai` draws the combined figure) and the 3,800-comparison figure of an earlier draft, now main-text Fig. 3, from Dataset S12 (folders FigS11-FigS13) |
| `figS13_average_homolog_distance.py` | Fig. S11, change of the average homolog distance when the proteins of sel3800 leave the candidate pool (Dataset S12, folder FigS13) |
| `figS12_umap_diversity.py` | Fig. S12: HDBSCAN maps of pdb3825 and sel3800 (A, B) and their joint UMAP coloured by the distance to the nearest other protein (C, D), from Dataset S12 (folder FigS14). Uses redraw_hdbscan_maps.py |
| `redraw_hdbscan_maps.py` | HDBSCAN-on-UMAP maps of Fig. S12 from the saved cluster tables (used by figS12_umap_diversity.py and si_pnas_local.py) |
| `figS15_S18_search_density.py` | Figs. S13-S16 (HHsearch and Foldseek top-hit changes) drawn on the workstation from Dataset S12 (folder FigS15_S18); local version of the cluster code in si_pnas_cluster.py |
| `set2_selection_states.py` | sel3800, the selection against the baseline template pool (38 rounds of 100), with the states of the rounds (cluster) |
| `set2_compare_sets.py` | sel3800 versus the plant proteins solved in 2021-2026 and random plant proteins (Dataset S10; Table S33, Fig. S19) |
| `embedding_distances.py` | Euclidean distances between ESM-2 mean embeddings (used by fig4_v6_selection.py) |
| `local_stats.py` | statistics of the comparison tables: real versus AI-selected additions (Table S27), template searches (Table S29), gene ages, AFDB v4 groups and crop species; writes `statistics/search_tests.tsv`, `counterfactual_*.tsv`, `genera_tests.tsv`, `v4_*.tsv` and `sets_among_species.tsv` |
| `fig4_v6_selection.py` | main-text Fig. 4, selection on the AFDB v6 candidate pool with three template pools (cluster). Uses embedding_distances.py |
| `fig4_v6_panels.py` | main-text Fig. 4, panels |
| `build_thermo_library.py`, `build_mega_d1.py` | thermostability template pool of main-text Fig. 4 and the sequences of the mega-scale Dataset 1 |
| `nolabel_hook.py` | re-exports the figures of a plotting script as label-free panels |
| `exact_p.py` | exact p values of correlation tests that underflow double precision (used by fig1_stats.py and si_pnas_cluster.py) |
| `fig1_stats.py` | statistics of main-text Fig. 1b and 1h-k of the first version, with the code of the 2024 notebook |
| `fig1hk_v6.py` | main-text Fig. 1h-k recomputed on the revision alignments (Dataset S5) |
| `orig_fig1b_why.py` | why the correlation of the original Fig. 1b was weak |
| `fig2d_counts.py` | main-text Fig. 2d counts rebuilt from the organism table |
| `conservation_compare.py` | conservation and gene age, plants versus the other groups |
| `disorder_group_stats.py` | disorder by group and plant proteome |
| `disorder_template_analysis.py` | disorder versus template distance as explanations of low pLDDT |
| `dtemplate_stats.py` | template-distance statistics (Figs. S5 and S6 and their tables). Needs stats_server |
| `dtemplate_stats_now.py` | the template-distance tables with the September 2026 PDB. Needs stats_server |
| `esm_stats_92385.py` | ESMFold statistics on all 92,385 proteins of Dataset S6. Needs stats_server |
| `esm_corr_92385.py` | ESMFold correlations by group and plant proteome (Dataset S6). Needs stats_server |
| `plant_plddt_factors.py` | joint model of what determines the pLDDT of plant proteins |
| `plddt_gap_decomposition.py` | decomposition of the pLDDT gap between plants and the other groups |

### Shared modules and pipeline scripts

| Script | Purpose |
|---|---|
| `compute_distances.py` | distances between ESM-2 mean embeddings: closest PDB template and nearest PDB sequence of every AFDB v6 model |
| `plant_library_distances.py` | average homolog distance and nearest structure template distance of the AFDB v6 plant proteins |
| `select_plants.py` | candidate pool, selection score and selection rounds |
| `make_selection_set2.py` | lists of the selected proteins in the form used by the other scripts |
| `family_metrics.py`, `set2_family_metrics.py` | homolog counts and distances of the compared sets and the random candidates (Table S33, Fig. S19) |
| `hdbscan_set2_clean.py`, `hdbscan_set2_clean_K200.py`, `hdbscan_pdb3825_clean.py` | UMAP and HDBSCAN clusters of sel3800 and pdb3825 (Fig. S12A, B) |
| `plot_dr_diversity_umap_opt_set2.py` | joint UMAP of sel3800 and pdb3825 (Fig. S12C, D) |
| `compare_dr_diversity_set2_pdb3825.py` | measures of spread and diversity of the two sets |
| `annotate_set2_uniprot.py` | UniProt annotation of sel3800 (REST API) |
| `summarize_pfam_set2.py` | Pfam domains of sel3800 from the hmmscan output |
| `prep_sel3800.py`, `prep_set2add.py` | GenEra inputs of sel3800 |
| `plot_sel3800_ages.py`, `pdb3825_ages.py`, `plot_sample_ages.py` | gene ages of sel3800, pdb3825 and the balanced sample from the GenEra output |
| `map_gene_ages.py` | age bins of the GenEra phylostrata |
| `plot_published_suite.py` | published gene-age maps joined to AFDB v6 |
| `stats_server.py` | statistics of plants versus the other groups and among the plant proteomes |
| `table_s2_subsamples.py` | balanced subsamples and proteome-level test of Table S2, and pdb3825 sequences per year; table `statistics/table_s2_subsamples.tsv` |
| `plot_merged_7groups.py`, `plot_plddt_density.py`, `plot_precise_esm.py`, `plot_template_distances.py`, `fig3_s13_panels.py` | plotting functions used by the figure scripts |

## search/ (HHsearch and Foldseek template searches; cluster)

Template pools: September 2026 PDB (`pdbonly`), baseline (`minus3825`, without the 3,825 recent plant sequences) and
baseline plus sel3800 (`set2`). HH-suite, MMseqs2 and Foldseek are called as command-line programs.

| Script | Purpose |
|---|---|
| `common.py` | shared paths and helpers |
| `build_hhdb_variant.py` | HH-suite databases of the September 2026 PDB and of the baseline template pool |
| `set2_build_hhdb.py` | HH-suite database of the baseline template pool plus sel3800 |
| `run_hhsearch_variant.py` | HHsearch of the 25,688 plant UniClust30 representative alignments against the first two databases |
| `run_hhsearch_reps.py` | functions used by run_hhsearch_variant.py (hit parsing, output) |
| `set2_run_hhsearch.py` | the same searches against the baseline plus sel3800 |
| `export_plant_reps.py`, `stage_rep_a3m.py` | OpenProteinSet alignments of the 25,688 plant UniClust30 representatives, the HHsearch queries |
| `export_foldseek_query_accs.py`, `stage_plant_queries_server.py`, `build_foldseek_query_db.py` | Foldseek query database of the AFDB v6 plant models |
| `download_pdb_mmcif.py` | PDB coordinate files for the Foldseek target databases |
| `foldseek_variant.py` | Foldseek databases and searches of the September 2026 PDB and the baseline template pool |
| `set2_foldseek.py` | Foldseek database (with the AFDB v6 models of sel3800) and searches of the baseline plus sel3800 |
| `set2_search_density.py` | top-hit changes, cohorts and first hits (Dataset S12, folder FigS15_S18; Figs. S13-S16, Table S28) |

## pipeline/ (data behind the datasets)

| Script | Purpose |
|---|---|
| `extract_v6.py`, `fetch_missing_v6.py`, `join_v6.py`, `add_taxonomy.py` | AFDB v6 models: fields read from the mmCIF files, models missing from the archives, joined tables, taxonomic groups (Datasets S3 and S4) |
| `merged_stats_and_scatter.py`, `plot_scatter_paper_style.py` | merged set of the 47 proteomes and Swiss-Prot: group tables and plots |
| `plddt_v4_vs_v6.py` | AFDB v4 versus v6 (Fig. S1, Table S3) |
| `export_merged.py`, `map_clusters.py`, `list_unfiltered.py`, `index_zips.py`, `fetch_neff.py`, `join_neff.py` | OpenProteinSet alignments: assignment to the AFDB v6 proteins (UniClust30 2018_08; Table S6), download, Neff and joined table (Dataset S5; fetch_af2style_neff.py in analysis/ for the Neff of the SI) |
| `03_rcsb_release_dates.py`, `04_count_candidates.py`, `05_export_jobs.py`, `06_extract_af_ca.py`, `07_fetch_pdb.py`, `08_compute_lddt.py`, `09_analyze.py`, `cif_ca.py` | accuracy of AFDB v6 models against experimental structures (Fig. S2, Table S4), in this order |
| `export_hashes.py`, `fetch_batch.py`, `fetch_precise.py`, `plot_esmfold.py` | ESM Atlas confidence (Dataset S6; Fig. S3, Table S5) |
| `run_aiupred.py`, `disorder_analysis.py`, `family_case.py`, `run_adopt.py` | intrinsic disorder (Dataset S7; Fig. S7, Table S16), enzyme families, and ADOPT on a subset |
| `export_fastas.py`, `panel_strata.py`, `plot_panel_bins.py` | homolog classes within the 47 proteomes (Dataset S8; Fig. S9, Table S18) |
| `sample_nr_queries.py`, `download_nr.py` | balanced sample and NCBI nr for GenEra (Dataset S9) |
| `fetch_pdb_chains.py`, `export_seqres_ids.py`, `build_pdb_fasta.py`, `build_complete_fasta.py`, `lookup_residue_parents.py`, `export_af_queries.py` | PDB and AFDB sequences for the embeddings |
| `extract_mean_shards.py`, `extract_brandes_shards.py`, `brandes_windows.py` | ESM-2 (650M) mean embeddings |
| `plot_plant_library.py` | plots of the two distances of the plant proteins |

## main_figures/ (main-text figures)

| Script | Purpose |
|---|---|
| `fig1_panels.py` | Fig. 1, panels |
| `fetch_uniprot_taxonomy.py`, `fig2_panels.py`, `fig2c_all_rows.py` | Fig. 2, counts and panels |
| `fig3_set2_panels.py`, `fig34_suggested_layout.py`, `pool_to_sel3800.py` | Fig. 3, panels and distances |
| `maintext_statistics.py` | statistics of the main-text figures |

## datasets/ (building the SI datasets)

| Script | Purpose |
|---|---|
| `build_s16.py` | Dataset S11, source data of the main-text figures (reads PyTorch tensors; needs torch) |
| `add_af2style_neff.py` | adds AF2-style Neff to Dataset S5 |
| `add_af2style_neff_other_datasets.py` | adds AF2-style Neff to the selection, homolog-class and gene-age datasets and FigS20 (Datasets S1, S8, S9 and S12) |
| `build_s16_fig4.py` | Dataset S11 folder Fig4_AFDB_v6 (source data of main-text Fig. 4) |
| `drop_wholealignment_neff.py` | removes the whole-alignment Neff columns from the datasets (13 November 2026) |
| `s17_prepare.py` | Dataset S12: the round arrays of Fig. S10D-F (folder FigS12) to TSV, and a summary of every table |
| `set2_build_dataset_s2.py` | Dataset S1 (Excel), the 3,800 proteins of sel3800 |
| `set2_genera_ages.py` | gene ages of sel3800 (Dataset S12, folder FigS20) |
| `set2_s17_selection_files.py` | Dataset S12 folders FigS12 and FigS13 (selection rounds and evaluation distances) |
| `set2_s17_figS14_files.py` | Dataset S12 folder FigS14 (UMAP-HDBSCAN maps and diversity measures) |
| `si_datasets_server.py` | per-protein tables behind Figs. S3 and S8 (analysis server). Needs plot_precise_esm and plot_published_suite |

## checks/ (one-off verifications)

| Script | Purpose |
|---|---|
| `compare_embeddings.py` | embeddings of the template pools of the first version of Fig. 4 versus the current extractor |
| `fig1dg_ref.py` | the Fig. 1d-g plant distances of the first version equal round 0 of its Fig. 3b |
| `fig1hk_source.py` | Jensen-Shannon distances of the original Fig. 1h-k table |
| `fig2_counts_post.py` | tidies the Fig. 2 plotted-count table of Dataset S11 |
| `fig2_counts_post2.py` | second tidy step of the Fig. 2 plotted-count table |
| `fig2b_check.py` | Fig. 2b counts versus the printed percentages |
| `genera_verify.py` | recomputes the gene-age numbers before their use in the SI |
| `jsd_grid.py` | Jensen-Shannon distance of Fig. 1h-k on the v6 alignments |
| `md_units.py` | units of the mdCATH table (Fig. 2e) |
| `mega_impact.py` | how Fig. 2c changes if all mega-scale rows are counted |
| `nb_stats_cells.py` | lists the statistics cells of the 2024 notebook |
| `orig_fig1b_check.py` | per-protein correlations of the original Fig. 1b table |
| `panel_n.py` | homolog-class counts (Dataset S8) |
| `reg_check.py` | AIUPred regressions of Dataset S7 |
| `stats_compare.py` | compares recomputed and earlier statistics tables |
| `t11_check.py` | alignment-depth correlations by group (Dataset S5) |
| `t11_check4.py` | Neff and Neff per residue correlations of plant proteins |
| `v4_plant_gap.py` | sequence lengths of the AFDB v4 plant proteins |
| `v4_unique_check.py` | unique sequences per species in AFDB v4 |
