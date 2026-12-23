"""Multilocus blocks and the block kernel."""
import numpy as np


def _standardise(g):
    g = g.astype(np.float32)
    mu = g.mean(1, keepdims=True)
    sd = g.std(1, keepdims=True)
    sd[sd == 0] = 1
    return (g - mu) / sd


def find_blocks(geno, chrom, pos, r2=0.5, span=50_000, max_snps=20, min_snps=3, window=500):
    """Greedy blocks of adjacent SNPs in linkage disequilibrium.

    A block starts at a seed SNP and is extended while the next SNP has r2 >= `r2` with the seed,
    lies within `span` bp of it, and the block holds fewer than `max_snps` SNPs. Blocks with fewer
    than `min_snps` SNPs are discarded.

    Returns a list of (first_index, last_index) pairs, both inclusive.
    """
    chrom = np.asarray(chrom)
    pos = np.asarray(pos)
    m, n = geno.shape
    blocks = []
    i = 0
    while i < m:
        cend = i + int(np.argmax(chrom[i:] != chrom[i])) if (chrom[i:] != chrom[i]).any() else m
        j = min(i + window, cend)
        z = _standardise(np.asarray(geno[i:j]))
        ld = (z @ z.T / n) ** 2
        b = j - i
        a = 0
        while a < b:
            e = a
            while e + 1 < b and (e + 1 - a) < max_snps and pos[i + e + 1] - pos[i + a] <= span and ld[a, e + 1] >= r2:
                e += 1
            if e - a + 1 >= min_snps:
                blocks.append((i + a, i + e))
                a = e + 1
            else:
                a += 1
        i = j
    return blocks


def block_classes(geno_block, min_freq=0.01):
    """Code the unphased multilocus genotype of each sample in one block as a class.

    Classes with a frequency below `min_freq` are pooled into one class.
    Returns (classes, n_classes).
    """
    sub = np.asarray(geno_block, dtype=np.int64)
    n = sub.shape[1]
    code = np.zeros(n, dtype=np.int64)
    for row in sub:
        code = code * 3 + row
    _, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    cls = rank[inv]
    ncommon = int((cnt[order] / n >= min_freq).sum())
    cls = np.where(cls < ncommon, cls, ncommon)
    ncls = ncommon + (1 if ncommon < len(order) else 0)
    return cls, ncls


def block_kernel(geno, chrom, pos, r2=0.5, span=50_000, max_snps=20, min_snps=3, min_freq=0.01, return_blocks=False):
    """Block kernel: sharing of multilocus genotype classes between samples.

    For every block the classes are one-hot coded and centred by class frequency. The kernel is the
    sum of cross-products over blocks, divided by the sum of f(1 - f) over all classes and blocks.

    geno : array (n_snps, n_samples) of 0/1/2 dosages, ordered by chromosome and position.
    """
    m, n = geno.shape
    blocks = find_blocks(geno, chrom, pos, r2=r2, span=span, max_snps=max_snps, min_snps=min_snps)
    K = np.zeros((n, n))
    denom = 0.0
    cols = np.arange(n)
    for first, last in blocks:
        cls, ncls = block_classes(geno[first:last + 1], min_freq=min_freq)
        if ncls < 2:
            continue
        ind = np.zeros((ncls, n), dtype=np.float32)
        ind[cls, cols] = 1
        f = ind.mean(1, keepdims=True)
        ind -= f
        K += (ind.T @ ind).astype(np.float64)
        denom += float((f * (1 - f)).sum())
    if denom == 0:
        raise ValueError("no informative blocks were found")
    K /= denom
    return (K, blocks) if return_blocks else K
