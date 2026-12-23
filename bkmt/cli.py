"""Command line interface."""
import argparse

import numpy as np
import pandas as pd

from . import __version__
from .blocks import block_kernel
from .cv import cross_validate, genomic_families
from .io import read_bed
from .kernels import vanraden_grm
from .model import adjust


def _kernel(args):
    geno, bim, fam = read_bed(args.bfile)
    K, blocks = block_kernel(geno, bim.chr.values, bim.pos.values, r2=args.r2, span=args.span, max_snps=args.max_snps,
                             min_snps=args.min_snps, min_freq=args.min_freq, return_blocks=True)
    np.save(args.out + ".block.npy", K)
    np.save(args.out + ".grm.npy", vanraden_grm(geno))
    fam[["fid", "iid"]].to_csv(args.out + ".id", sep="\t", index=False, header=False)
    pd.DataFrame([(bim.chr[a], bim.pos[a], bim.pos[b], b - a + 1) for a, b in blocks], columns=["chr", "start", "end", "n_snps"]).to_csv(args.out + ".blocks.tsv", sep="\t", index=False)
    print(f"{len(fam)} samples, {len(bim)} SNPs, {len(blocks)} blocks")


def _cv(args):
    K = np.load(args.kernel + ".block.npy")
    G = np.load(args.kernel + ".grm.npy")
    ids = pd.read_csv(args.kernel + ".id", sep="\t", header=None, dtype=str)[1].values
    ph = pd.read_csv(args.pheno, sep=None, engine="python", dtype={args.id: str}).drop_duplicates(args.id).set_index(args.id).reindex(ids)
    cov = pd.get_dummies(ph[args.covar], drop_first=True, dtype=float).values if args.covar else np.zeros((len(ids), 0))
    y = adjust(pd.to_numeric(ph[args.trait], errors="coerce").values, cov)
    Z = np.column_stack([adjust(pd.to_numeric(ph[c], errors="coerce").values, cov) for c in args.aux]) if args.aux else None
    fam = genomic_families(G, args.families) if args.design == "family" else None
    res = pd.DataFrame(cross_validate(K, y, Z=Z, families=fam, k=args.folds, repeats=args.repeats, penalty=args.penalty, seed=args.seed))
    res.to_csv(args.out, sep="\t", index=False)
    print(f"mean r = {res.r.mean():.3f} over {len(res)} folds ({'BKMT' if Z is not None else 'block-kernel BLUP'}, {args.design} folds)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="bkmt", description="Block-kernel multi-trait genomic prediction")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    k = sub.add_parser("kernel", help="build the block kernel and the SNP relationship matrix from PLINK files")
    k.add_argument("--bfile", required=True, help="PLINK prefix (.bed/.bim/.fam)")
    k.add_argument("--out", required=True, help="output prefix")
    k.add_argument("--r2", type=float, default=0.5)
    k.add_argument("--span", type=int, default=50_000)
    k.add_argument("--max-snps", type=int, default=20)
    k.add_argument("--min-snps", type=int, default=3)
    k.add_argument("--min-freq", type=float, default=0.01)
    k.set_defaults(func=_kernel)
    c = sub.add_parser("cv", help="cross-validate BKMT or block-kernel BLUP")
    c.add_argument("--kernel", required=True, help="prefix written by 'bkmt kernel'")
    c.add_argument("--pheno", required=True, help="phenotype table (csv or tsv)")
    c.add_argument("--id", default="id", help="sample ID column")
    c.add_argument("--trait", required=True, help="target trait column")
    c.add_argument("--aux", nargs="*", default=[], help="auxiliary trait columns; omit for block-kernel BLUP")
    c.add_argument("--covar", nargs="*", default=[], help="fixed-effect columns removed from all traits")
    c.add_argument("--design", choices=["family", "random"], default="family")
    c.add_argument("--families", type=int, default=30)
    c.add_argument("--folds", type=int, default=10)
    c.add_argument("--repeats", type=int, default=10)
    c.add_argument("--penalty", type=float, default=50.0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    c.set_defaults(func=_cv)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
