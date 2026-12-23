"""Reading PLINK binary genotypes."""
import numpy as np
import pandas as pd

_LUT = np.array([0, -1, 1, 2], dtype=np.int8)  # bed codes 00, 01 (missing), 10, 11 -> copies of A2


def read_bed(prefix, chunk=20000):
    """Read a PLINK .bed/.bim/.fam file set.

    Returns
    -------
    geno : ndarray, int8, shape (n_snps, n_samples)
        Copies of allele A1 (0/1/2); missing genotypes are set to the rounded SNP mean.
    bim : DataFrame with columns chr, snp, cm, pos, a1, a2
    fam : DataFrame with columns fid, iid, pat, mat, sex, pheno
    """
    bim = pd.read_csv(prefix + ".bim", sep=r"\s+", header=None, names=["chr", "snp", "cm", "pos", "a1", "a2"], dtype={"chr": str})
    fam = pd.read_csv(prefix + ".fam", sep=r"\s+", header=None, names=["fid", "iid", "pat", "mat", "sex", "pheno"], dtype=str)
    m, n = len(bim), len(fam)
    nbytes = (n + 3) // 4
    geno = np.empty((m, n), dtype=np.int8)
    with open(prefix + ".bed", "rb") as fh:
        magic = fh.read(3)
        if magic != b"\x6c\x1b\x01":
            raise ValueError("not a SNP-major PLINK .bed file")
        for start in range(0, m, chunk):
            stop = min(start + chunk, m)
            raw = np.frombuffer(fh.read(nbytes * (stop - start)), dtype=np.uint8).reshape(stop - start, nbytes)
            two = np.stack([(raw >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(stop - start, nbytes * 4)[:, :n]
            g = _LUT[two]
            miss = g < 0
            if miss.any():
                mean = np.where(miss, 0, g).sum(1) / np.maximum((~miss).sum(1), 1)
                g = np.where(miss, np.rint(mean)[:, None].astype(np.int8), g)
            geno[start:stop] = 2 - g  # copies of A1
    return geno, bim, fam
