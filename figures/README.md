# Figure code

Code that draws Figures 1–6, Supplementary Figure S1 and the table-of-contents graphic of

> Shen L, Zhou Y, Zhang F, Fan S, Zhang M, Guo J, Wei Z. Lymphocyte count is a more heritable and more predictable target than the heterophil-to-lymphocyte ratio for genomic selection in chickens.

| Command | Output |
|---|---|
| `python fig1.py` | Figure 1. Design and population structure |
| `python fig2_6.py 2` | Figure 2. Heritable variation in the two counts and their ratio |
| `python fig2_6.py 3` | Figure 3. Accuracy of GBLUP and family structure |
| `python fig2_6.py 4` | Figure 4. BKMT and its comparison with GBLUP and 15 other models |
| `python fig2_6.py 5` | Figure 5. What BKMT uses |
| `python fig2_6.py 6` | Figure 6. Association analysis of lymphocyte count |
| `python fig2_6.py S1` | Figure S1. Association analysis of heterophil count and H/L |
| `python toc.py` | Table-of-contents graphic |

`schem.py` draws the model schematic of Figure 4a, `sty.py` holds the fonts, colours and sizes, and `compat.py` supplies stand-ins that are used when SciPy is not installed.

## Requirements

Python 3.9 or later with numpy, pandas, matplotlib and openpyxl. SciPy is optional. Arial must be installed; on a system without it, copy `Arial*.ttf` into a folder named `fonts` next to the scripts.

## Usage

Run the scripts from the folder that holds the input files. Several figures can be drawn in one call:

```
python fig1.py
python fig2_6.py 2 3 4 5 6 S1
python toc.py
```

Each figure is written to `out/` as a PDF (vector, fonts embedded) and a PNG (450 dpi). Set the environment variable `FIG_OUT` to write Figures 1–6 and S1 to another folder; `toc.py` takes the output folder as its first argument.

## Input files

| File | Content |
|---|---|
| `pheno_matched.csv`, `data_extra/` | phenotype tables of the birds |
| `G_add.npy`, `G_hap.npy` | SNP relationship matrix and block kernel of the 1,421 birds |
| `geno_rows.npz`, `blocks_meta.tsv.gz` | genotype rows and block definitions shown in Figures 1a and 4a |
| `results/`, `results_L/` | tables behind every panel: variance components, cross-validation folds and association statistics |

These files hold individual genotypes and phenotypes. They are confidential and are not deposited here. They are available from the corresponding authors on reasonable request.
