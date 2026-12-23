import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
from simulate import simulate  # noqa: E402

from bkmt import BKMT, block_kernel, cross_validate, family_folds, genomic_families, reml_h2, vanraden_grm  # noqa: E402


def test_kernels_and_model():
    geno, chrom, pos, y, Z = simulate(n_families=10, family_size=20, n_snps=1600)
    n = geno.shape[1]
    K, blocks = block_kernel(geno, chrom, pos, return_blocks=True)
    G = vanraden_grm(geno)
    assert K.shape == G.shape == (n, n) and len(blocks) > 0
    assert np.allclose(K, K.T) and abs(np.trace(K) / n - 1) < 0.5
    assert 0 < reml_h2(K, y - y.mean()) < 1
    fam = genomic_families(G, 10)
    fold = family_folds(fam, 5)
    assert all(len(set(fold[fam == f])) == 1 for f in np.unique(fam))
    train, test = np.nonzero(fold != 0)[0], np.nonzero(fold == 0)[0]
    model = BKMT().fit(K, Z, y, train)
    state, genetic = model.predict(test, return_parts=True)
    assert np.allclose(model.predict(test), state + genetic)
    res = cross_validate(K, y, Z=Z, families=fam, k=5, repeats=1)
    assert np.mean([r["r"] for r in res]) > 0


def test_plink_round_trip(tmp_path):
    from write_plink import write_bed

    from bkmt import read_bed

    geno, chrom, pos, _, _ = simulate(n_families=5, family_size=7, n_snps=400)
    prefix = str(tmp_path / "x")
    write_bed(prefix, geno, chrom, pos)
    back, bim, fam = read_bed(prefix)
    assert np.array_equal(back, geno) and len(bim) == geno.shape[0] and len(fam) == geno.shape[1]
