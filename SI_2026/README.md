# Data and code: PNAS manuscript 2026-25352

Datasets, Python scripts and statistics tables of the Supporting Information of PNAS manuscript 2026-25352: the datasets
of the SI (Datasets S1-S12), the Python scripts that built them, drew the SI figures and computed the SI statistics,
and the resulting statistics tables.

## Contents

```
datasets/     Datasets S1-S12, numbered as in the SI; datasets/README.txt describes every file and its columns,
              Dataset_S11_* and Dataset_S12_* have their own README.txt (source data of the main-text and SI figures)
scripts/      analysis/ (figures and statistics), search/ (HHsearch and Foldseek), pipeline/ (data behind
              the datasets), main_figures/, datasets/ (building the datasets), checks/ (verifications);
              scripts/README.md lists every script
statistics/   statistics tables behind the SI (tab-separated); main_text_fig1/ holds those of main-text Fig. 1
```

## Large files

The 4 dataset files of 50 MB or more (about 1.3 GB) are in the Zenodo record https://doi.org/10.5281/zenodo.23925266, not here;
`datasets/LARGE_FILES_ON_ZENODO.md` lists them with their MD5 sums and where they belong.

## Environment

Python 3.8 to 3.12 on the different machines; `requirements.txt` gives the package versions of the workstation
environment (Python 3.10). File paths in the scripts are placeholders (`/path/to/...`)
for the folders of the original analysis.

## Data sources

The datasets are derived from public resources, cited in the SI: AlphaFold Protein Structure Database (versions 4 and
6), RCSB Protein Data Bank, UniProtKB, OpenProteinSet, ESM Metagenomic Atlas, published GenEra gene ages, FireProtDB,
the mega-scale stability dataset, Meltome Atlas, MaveDB and mdCATH. Please also follow the terms of these resources.

## Licence

Code: MIT (`../LICENSE`). Data and tables in `datasets/` and `statistics/`: CC BY 4.0 (`../LICENSE-DATA.md`).

## Citation

Citation details will be added on publication.
