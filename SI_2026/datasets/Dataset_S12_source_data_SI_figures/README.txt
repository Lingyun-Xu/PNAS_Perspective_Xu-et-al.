Dataset S12. Source data of the SI figures (concise PNAS SI, Figs. S1-S21)
==========================================================================

Folders are named after the figure numbers of the concise PNAS SI. In the current SI (Fig. S1
of the concise SI became main-text Fig. 1a and was removed) they hold:
  FigS02      -> Fig. S1  (AFDB v4 versus v6)
  FigS03      -> Fig. S2  (pLDDT versus lDDT-Ca)
  FigS06_S07  -> Figs. S5 and S6 (closest-template and nearest-PDB distances), and main-text Fig. 1b, 1d-g
  FigS11      -> Fig. S10A-C (candidate pool, round 0)
  FigS12      -> Fig. S10D-F (selection rounds; candidate_pool_and_rounds_AI.png, figS11_S13_candidate_pool.py option
                 s10ai)
  FigS13      -> Fig. S11 (change of the average homolog distance), and main-text Fig. 3 (evaluation_distances.parquet:
                 base_3800, real_3800, ai_3800, d_average_homolog and d_average_homolog_after of the 175,796 evaluated
                 candidates)
  FigS14      -> Fig. S12 (A, B: UMAP-HDBSCAN maps of pdb3825 and sel3800; C, D: joint UMAP coloured by the
                 nearest-neighbour distance; figS12_umap_diversity.py)
  FigS15_S18  -> Figs. S13-S16 (HHsearch and Foldseek)
  FigS19      -> Fig. S17 (alignment depth of the compared sets)
  FigS20      -> Fig. S18 (gene ages of the selection)
sel3800 (15 Nov 2026 revision): the 3,800 candidates selected against the baseline template pool (the September 2026
PDB without pdb3825), 38 rounds of 100 with both distances recomputed after every round; it is also the AI addition of
main-text Fig. 3. Every folder that depends on the selection (FigS12-FigS15_S18, FigS19, FigS20) was rebuilt for it.
The other SI figures of the SI are drawn from Datasets S5-S10 (Table S36 of that SI). The figure numbers
below are those of the concise PNAS SI.

Each folder holds the table(s) one SI figure was drawn from. Figures drawn from another dataset of the SI point to it
instead of duplicating it. Unless stated otherwise, pLDDT is the AFDB v6 global pLDDT, groups (tax_group7) are the seven
taxonomic groups of Section 1, and distances are Euclidean distances between ESM-2 (650M) mean embeddings.
Each distance has a name (concise SI Table S1): closest-template distance (d_temp, to the closest template used by the
model), nearest-PDB distance (at model building, or September 2026), nearest template-pool distance (d_min, to the
template pool of the selection), average homolog distance (d_avg, mean distance from a candidate to the other
candidates of the candidate pool, itself not counted), pairwise distance (between two proteins) and top-hit distance
(to the top HHsearch or Foldseek hit).
Protein sets: candidate pool (179,596 unique AFDB v6 plant sequences without a PDB chain; its members are candidates);
September 2026 PDB template pool (186,823 unique PDB sequences); baseline template pool (the same without pdb3825;
182,998); the selection, sel3800 (chosen against the baseline template pool).
d_avg values exclude the candidate's own zero distance. The selection code divides by the number of candidates including
the candidate itself; this rescales all values of a round by the same factor (N - 1)/N and changes no ranking.
Plotting code: SI_2026/scripts/si_pnas_server.py (Figs. S1, S3-S5, S9, S10), si_pnas_cluster.py (S6, S7),
figS11_S13_candidate_pool.py (S11, S12), figS13_average_homolog_distance.py (S13), figS15_S18_search_density.py
(S15-S18) and si_pnas_local.py (S2, S8 composite, S14, S20, S21). Files are tab-separated unless they are .parquet.

Fig. S1  Global pLDDT density by group (AFDB v6 merged set)
  -> Dataset S5 (Dataset_S5_alignment_depth/merged_neff.parquet): columns plddt_global, tax_group7; 991,829 proteins.

Fig. S2  AFDB v4 versus v6 global pLDDT
  FigS02/plddt_v4_vs_v6_entries.tsv.gz  503,005 matched entries: entry, db_accession, organism_v4, tax_group7, plddt_v4,
                                         plddt_v6, diff (v6 - v4), same_sequence, source_v6 (panels A-C)
  FigS02/plddt_v4_vs_v6_summary.tsv     15 subsets: n, Pearson r, Spearman rho, Lin's CCC, mean difference with 95% CI,
                                         limits of agreement, share changing > 5 units, share crossing 70 (panel D; Table S6)

Fig. S3  Mapped pLDDT versus lDDT-Calpha (AFDB v6 models versus post-2018 experimental structures)
  FigS03/lddt_primary.tsv  12,222 eligible model-structure pairs (status = ok for the 8,181 scored): db_accession,
                           n_ca, n_lddt, lddt_ca, plddt_mapped, rmsd_ca, plddt_global, tax_group7, proteome, PDB, CHAIN,
                           n_obs, emethod

Fig. S4  AF2 (AFDB v6) versus ESMFold pLDDT
  -> Dataset S6 (Dataset_S6_ESMFold_confidence/esmfold_vs_afdb_v6_per_protein.tsv): afdb_v6_plddt_global,
     esmfold_plddt, tax_group7; 92,385 proteins.

Fig. S5  Global pLDDT versus alignment depth
  -> Dataset S5 (merged_neff.parquet): msa_raw_depth (A, number of sequences in the AFDB MSA), AF2-style_Neff (B,
     plotted as log10(AF2-style_Neff + 1)), AF2-style_Neff / query_length (C, Neff/length), plddt_global, tax_group7.

Figs. S6 and S7  Template distance and nearest-PDB distance
  FigS06_S07/template_distances.parquet  991,829 proteins of the merged AFDB v6 set: plddt_global, tax_group7, in_pdb (the
     protein has its own PDB structure), n_templates, d_template_min (closest-template distance d_temp: to the closest
     template used by the model), d_nearest_asof (nearest-PDB distance at model building: to the nearest PDB chain
     released on or before 3 February 2021, the newest template date of the models; own structures removed),
     d_nearest_now (nearest-PDB distance, September 2026), with the identifiers of the closest template and nearest
     chains.
     Fig. S6: A, in_pdb = false and d_template_min defined (906,513); B, in_pdb = true (39,524); C, both (946,037).
     Fig. S7: d_template_min versus d_nearest_asof (A-C) or d_nearest_now (D-F), same subsets.
     Tables S16-S18: in_pdb = false; d_template_min for the 906,513 models with it defined, d_nearest_asof and
     d_nearest_now for all 951,630 (45,090 built without templates and 27 whose templates could not be mapped have
     no d_template_min). Computed with dtemplate_stats.py (SI_2026/scripts; results in SI_2026/statistics/dtemplate_*.tsv).

Fig. S8  Intrinsic disorder (AIUPred)
  -> Dataset S7 (Dataset_S7_disorder): merged_per_protein.parquet (558,194 entries; B and C), D1_binned.csv (A),
     D2_per_proteome_medians.csv (D), disorder_by_superkingdom.csv.

Fig. S9  Homolog class within the 47 proteomes
  -> Dataset S8 (Dataset_S8_homolog_class): panel_strata.parquet (554,943 proteins; C plots AF2-style_Neff),
     panel_bin_summary.csv.

Fig. S10  Published gene ages joined to AFDB v6
  -> Dataset S9 (Dataset_S9_published_gene_ages): published_gene_ages_afdb_v6.tsv (190,434 proteins), suite_bin_summary.csv.

Figs. S11-S13 share the definitions of the selection (select_plants.py):
  candidate pool     the 179,596 unique sequences of the 182,501 AFDB v6 plant accessions without a SIFTS-mapped PDB
                     chain, in the order of the selection (pool_position); in a selection round, the candidates still
                     in the candidate pool
  template pool      the September 2026 PDB template pool (186,823 unique protein sequences) or the baseline template
                     pool (182,998, without pdb3825, the 3,825 plant sequences first released after 3 February 2021),
                     plus added proteins
  d_nearest_*        nearest template-pool distance d_min: raw minimum distance from a candidate to the template pool
  d_average_homolog  d_avg: mean distance from a candidate to the other candidates of the candidate pool (in a selection
                     round, to the other candidates still in it); the candidate's own zero distance is not counted
                     (round 0: sum over the other candidates / 179,595; later rounds of FigS12: the stored round
                     values x N_r / (N_r - 1), N_r = candidates in that round)
  Figures: SI_2026/scripts/figS11_S13_candidate_pool.py <this dataset folder> <output folder> s11 s12. Pool positions
  are not linked to accessions, except in FigS13 (seq_id) and for the selected proteins (selected_accessions_*.tsv).

Fig. S11  Candidate pool against the September 2026 PDB template pool and the baseline template pool
  FigS11/candidate_pool_round0.tsv.gz  the 179,596 candidates: d_nearest_complete (to the September 2026 PDB template
                                       pool; A), d_nearest_without_pdb3825 (to the baseline template pool; B),
                                       d_average_homolog, nearest_is_pdb3825 (black dots in A: the nearest template is
                                       a pdb3825 sequence). The same values (to float32 rounding: largest differences
                                       0.004 for the minima and 5e-6 for d_average_homolog) are computed again by
                                       set2_selection_states.py, whose round 0 is the first row of FigS12.

Fig. S12  Selection rounds of sel3800 (SI Fig. S10D-F)
  FigS12/sel3800_rounds_0_and_37.tsv.gz  every candidate still in the candidate pool at round 0 (179,596) and round 37,
                                         the last (175,896): round, pool_position (position in the candidate pool),
                                         seq_id, d_nearest_library (to the baseline template pool plus the proteins
                                         selected in earlier rounds), d_average_homolog, selected_this_round
  FigS12/selected_accessions_sel3800.tsv  all 3,800 selected sequences (3,803 accessions): round, rank_in_round, score,
                                         min_dist (d_min) and avg_dist (d_avg, without the self distance) when
                                         selected, pLDDT, organism
  FigS12/limits.json                     histogram range of the density differences (Figs. S11 and S12)
  Written by set2_s17_selection_files.py from the outputs of set2_selection_states.py (which repeats the 38 rounds and
  checks that every round picks the same 100 proteins as the first run of 28 Oct 2026).

Fig. S13  Change of the average homolog distance when the candidates of sel3800 leave the candidate pool
  FigS13/davg_change.tsv.gz  the 175,796 candidates not in sel3800: seq_id, d_avg (candidate pool of 179,596),
                             d_avg_without_sel3800 (after the 3,800 candidates of sel3800 leave it), change_sel3800
                             (plotted). Adding pdb3825 (PDB sequences, not candidates) changes no d_avg. Figure by
                             figS13_average_homolog_distance.py
  FigS13/davg_change_summary.json  sizes, medians and ranges of the changes
  The real-versus-AI comparison (main-text Fig. 3; SI Table S27) uses the files below.
  FigS13/evaluation_distances.parquet  175,796 candidates not in sel3800: pool_position, seq_id, base_3800 (d_min to
                                       the baseline template pool), real_3800 (with the 3,825 pdb3825 sequences added =
                                       the September 2026 PDB template pool), ai_3800 (with sel3800 added),
                                       d_average_homolog (candidate pool of 179,596; y axis of Fig. 3A, B) and
                                       d_average_homolog_after (candidate pool after sel3800 has left it, 175,796; y axis
                                       of Fig. 3C)
  FigS13/real_vs_ai_metrics.tsv        the comparison statistics by species group
  FigS13/summary.json                  reproduction checks and set overlaps

Fig. S14  UMAP and HDBSCAN maps (SI Fig. S12)
  FigS14/hdbscan_on_umap*.tsv  umap1, umap2 and HDBSCAN cluster (-1 = noise) for pdb3825 (A, K97 file) and sel3800
                               (B, K115 file: hdbscan_sel3800_clean_K200.py, the best of the same grid with K up to 200;
                               score 0.570, silhouette 0.40, 33% noise), with the protein identifiers
  FigS14/joint_umap_nn1_pdb3825_sel3800.tsv   Fig. S12C, D: one UMAP of both sets (embeddings standardized over the 7,625
                               proteins of pdb3825 and sel3800, PCA50, UMAP n_neighbors 30, min_dist 0.45, random_state 0;
                               plot_dr_diversity_umap_opt.py): cohort, umap1, umap2, nn1_joint_z (Euclidean distance to the
                               nearest other protein of either set in the standardized 1,280-dimensional space), HDBSCAN
                               labels of that script (not shown), seq_id (sel3800) or embed_id (pdb3825)
  FigS14/diversity_metrics_sel3800_pdb3825.tsv, diversity_metric_winners.tsv   the 15 diversity measures for each set and
                               which set is more diverse on each (compare_dr_diversity_3800_pdb3825.py)
  Copied unchanged from the cluster outputs by set2_s17_figS14_files.py.

Figs. S15-S18  HHsearch and Foldseek top hits before and after additions (SI Figs. S13-S16)
  Both additions start from the baseline template pool: sel3800 adds the 3,800 selected AFDB v6 models (named
  sel_AF-<accession>-F1), pdb3825 the 3,825 recent plant PDB sequences (giving the September 2026 PDB template pool).
  Candidates: the candidate pool without sel3800; HHsearch, the UniClust30 representative alignments, top hits with
  probability >= 50%; Foldseek, the AFDB v6 models, top hits with E <= 1e-3.
  FigS15_S18/{hhsearch,foldseek}_cohort.tsv   per candidate with a top hit in all three searches: top hit and top-hit
                                              distance in each (minus3825 = baseline template pool; pdbonly = September
                                              2026 PDB template pool; set2 = baseline template pool + sel3800);
                                              d_average_homolog (d_avg, candidate pool of 179,596)
  FigS15_S18/{search}_{set}_pairs.tsv         the candidates of each comparison: d_before, d_after, top_is_added,
                                              top_after, d_average_homolog (S15 hhsearch_sel3800, S16 hhsearch_pdb3825,
                                              S17 foldseek_sel3800, S18 foldseek_pdb3825)
  FigS15_S18/summary.tsv, new_coverage.tsv    the values of the search tables and the first-hit counts
  Written by campaign/set2/set2_search_density.py (cluster); figures by figS15_S18_search_density.py.

Fig. S19  Alignment depth of the compared sets (SI Fig. S17)
  FigS19/neff_sets.tsv        14,041 set members (sel3800, full-length pdb3825, two random sets): AF2-style_Neff and
                              log10_AF2-style_Neff (plotted; empty when the protein has no alignment)
  FigS19/neff_sets_tests.tsv  the values of the alignment-depth table (AF2-style Neff); plot_neff_sets.py

Fig. S20  Gene age of the selection (SI Fig. S18)
  FigS20/sel3800_genera_ages.csv  GenEra phylostratum, rank, taxonomic representativeness, age_bin, plddt_global,
                                  AF2-style_Neff (A), frac_disordered, for the 3,800 proteins of sel3800. GenEra assigns
                                  each gene its own age, so 3,555 ages come from earlier runs and 245 from a run of
                                  November 2026, all with the NCBI nr of 1 October 2026 and the same options
                                  (set2_genera_ages.py); pLDDT and AF2-style Neff from Dataset S5.
  -> pdb3825 ages and the other set measures: Dataset S10.

Fig. S21  Comparison of the sets (SI Fig. S19; all proteins of each set)
  -> Dataset S10 (Dataset_S10_compared_protein_sets/per_protein_comparison.tsv): one row per protein of each set (17,866;
     set2_compare_sets.py). Panel I: d_nearest_plant, the pairwise distance to the nearest other plant sequence among the
     182,286 unique plant sequences of the AFDB v6 set (identical sequences not counted); panel J: d_mean_plant, the mean
     distance to all other plant sequences (identical sequences not counted); both from campaign/set2/
     set2_family_metrics.py. Not the average homolog distance of the selection, which is defined only within the
     candidate pool. Also: n_within_1.0 / 1.5 / 2.0 (plant sequences within these pairwise distances) and d_homolog_mean
     (the mean including the identical sequence).
