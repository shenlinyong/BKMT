"""Additive genomic relationship matrix."""
import numpy as np


def vanraden_grm(geno, chunk=20000):
    """VanRaden (2008) genomic relationship matrix.

    geno : array (n_snps, n_samples) of 0/1/2 dosages.
    """
    m, n = geno.shape
    G = np.zeros((n, n))
    denom = 0.0
    for start in range(0, m, chunk):
        x = np.asarray(geno[start:start + chunk], dtype=np.float32)
        p = x.mean(1, keepdims=True) / 2
        x -= 2 * p
        G += (x.T @ x).astype(np.float64)
        denom += float((2 * p * (1 - p)).sum())
    return G / denom
