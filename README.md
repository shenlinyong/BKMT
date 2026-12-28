# BKMT

Block-kernel multi-trait genomic prediction.

BKMT predicts a target trait from two sources of information:

1. **A multilocus block kernel.** Adjacent SNPs in linkage disequilibrium are grouped into blocks. Within a block, each distinct unphased multilocus genotype is one class, and the kernel measures how often two individuals share a class.
2. **Auxiliary traits** recorded on every individual, such as body measurements. They are fitted by ridge regression.

The model is

```
y = Z b + g + e,    g ~ N(0, K σ²g)
```

where `Z` holds the auxiliary traits, `b` their ridge weights and `K` the block kernel. The ridge part is fitted first, the residual is predicted by BLUP with `K`, and the two parts are added.

The model was developed for lymphocyte count in chickens, a component of the heterophil-to-lymphocyte ratio.

## Installation

```bash
git clone https://github.com/shenlinyong/BKMT.git
cd BKMT
pip install .
```

Requires Python 3.9 or later with NumPy, SciPy and pandas.

## Quick start

```bash
python examples/simulate.py
```

simulates a structured population and compares GBLUP, block-kernel BLUP and BKMT with whole families held out.

### Command line

```bash
# simulated PLINK files and phenotype table
python examples/write_plink.py demo

# 1. build the block kernel and the SNP relationship matrix
bkmt kernel --bfile demo --out demo

# 2. cross-validate BKMT with genomic families held out
bkmt cv --kernel demo --pheno demo.pheno.tsv --trait trait \
        --aux aux1 aux2 aux3 aux4 aux5 --covar batch \
        --design family --families 20 --out demo.cv.tsv
```

Omit `--aux` to run block-kernel BLUP. Use `--design random` for random folds.

`bkmt kernel` writes

| file | content |
|---|---|
| `<out>.block.npy` | block kernel |
| `<out>.grm.npy` | SNP relationship matrix (VanRaden) |
| `<out>.blocks.tsv` | chromosome, start, end and number of SNPs of each block |
| `<out>.id` | sample IDs in kernel order |

### Python

```python
import numpy as np
from bkmt import BKMT, block_kernel, read_bed, vanraden_grm, genomic_families, cross_validate

geno, bim, fam = read_bed("mydata")              # SNPs x samples, 0/1/2
K = block_kernel(geno, bim.chr.values, bim.pos.values)
G = vanraden_grm(geno)

model = BKMT(penalty=50).fit(K, Z, y, train)      # Z: auxiliary traits, y: target trait
pred = model.predict(test)
state, genetic = model.predict(test, return_parts=True)

families = genomic_families(G, 30)
results = cross_validate(K, y, Z=Z, families=families)
```

## Options

| step | option | default | meaning |
|---|---|---|---|
| blocks | `--r2` | 0.5 | minimum r² between a SNP and the first SNP of its block |
| blocks | `--span` | 50000 | maximum block length in bp |
| blocks | `--max-snps` / `--min-snps` | 20 / 3 | SNPs per block |
| blocks | `--min-freq` | 0.01 | classes below this frequency are pooled |
| model | `--penalty` | 50 | ridge penalty on the standardised auxiliary traits |
| validation | `--design` | family | `family` holds out whole genomic families, `random` uses random folds |
| validation | `--families` | 30 | number of genomic families (average-linkage clustering of 1 − G) |

Target and auxiliary traits are adjusted for the columns given with `--covar` before fitting. Missing auxiliary values are set to the trait mean. The variance ratio of the kernel part is estimated by REML in each training set.

## Input

- Genotypes: PLINK `.bed/.bim/.fam`, sorted by chromosome and position. Missing genotypes are replaced by the rounded SNP mean, so impute beforehand where possible.
- Phenotypes: a csv or tsv table with a sample ID column (`--id`, default `id`), the target trait, and any auxiliary traits and covariates.

## Tests

```bash
pip install pytest
pytest
```

## Figures of the paper

The folder `figures/` holds the code that draws Figures 1–6, Supplementary Figure S1 and the table-of-contents graphic of the paper for which BKMT was developed. See `figures/README.md`.

## License

MIT

## Contact

Linyong Shen, College of Animal Science and Technology, Northwest A&F University. shenlinyong@nwafu.edu.cn
