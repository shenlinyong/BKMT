"""Simulate a small structured population and run BKMT on it."""
import numpy as np

from bkmt import BKMT, block_kernel, cross_validate, genomic_families, vanraden_grm


def simulate(n_families=20, family_size=30, n_snps=4000, n_aux=5, seed=1):
    rng = np.random.default_rng(seed)
    n = n_families * family_size
    seg = 8  # SNPs per haplotype segment, to create linkage disequilibrium
    nseg = n_snps // seg
    ancestral = rng.integers(0, 2, size=(nseg, 3, seg)).astype(np.int8)  # three ancestral haplotypes per segment
    draw = rng.integers(0, 3, size=(n_families, 4, nseg))
    founders = ancestral[np.arange(nseg)[None, None, :], draw]  # (family, founder haplotype, segment, SNP)
    pick = rng.integers(0, 4, size=(n, 2, nseg))
    fam = np.repeat(np.arange(n_families), family_size)
    hap = founders[fam[:, None, None], pick, np.arange(nseg)[None, None, :]]
    geno = hap.sum(1).reshape(n, nseg * seg).T.astype(np.int8)
    geno = geno[geno.std(1) > 0]
    m = geno.shape[0]
    chrom = np.repeat(["1"], m)
    pos = np.arange(m) * 500
    effects = rng.normal(0, 1, m) * (rng.random(m) < 0.05)
    g = (geno - geno.mean(1, keepdims=True)).T @ effects
    g = g / g.std() * np.sqrt(0.3)
    state = rng.normal(0, np.sqrt(0.3), n)  # non-genetic state of the animal
    y = g + state + rng.normal(0, np.sqrt(0.4), n)
    Z = state[:, None] * rng.uniform(0.3, 1, n_aux) + rng.normal(0, 1, (n, n_aux))
    return geno, chrom, pos, y, Z


if __name__ == "__main__":
    geno, chrom, pos, y, Z = simulate()
    K = block_kernel(geno, chrom, pos)
    G = vanraden_grm(geno)
    families = genomic_families(G, 20)
    for name, kernel, aux in [("GBLUP", G, None), ("block-kernel BLUP", K, None), ("BKMT", K, Z)]:
        res = cross_validate(kernel, y, Z=aux, families=families, repeats=3)
        print(f"{name:18s} r = {np.mean([r['r'] for r in res]):.3f}")
    model = BKMT().fit(K, Z, y, train=np.arange(0, len(y), 2))
    print("prediction of the first five held-out animals:", np.round(model.predict(np.arange(1, 10, 2)), 2))
