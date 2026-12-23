"""Genomic families and cross-validation."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .model import BKMT, kernel_blup


def genomic_families(G, n_families=30):
    """Families from average-linkage clustering of 1 - G."""
    D = 1 - np.asarray(G, dtype=float)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    D = np.clip(D, 0, None)
    return fcluster(linkage(squareform(D, checks=False), method="average"), n_families, criterion="maxclust")


def random_folds(n, k=10, seed=0, strata=None):
    """Random folds, optionally balanced within strata (for example hatch batch)."""
    rng = np.random.default_rng(seed)
    fold = np.empty(n, dtype=int)
    groups = [np.arange(n)] if strata is None else [np.nonzero(np.asarray(strata) == s)[0] for s in np.unique(strata)]
    for idx in groups:
        idx = rng.permutation(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def family_folds(families, k=10, seed=0):
    """Folds that keep every family whole. Families are assigned to the smallest fold in random order."""
    rng = np.random.default_rng(seed)
    families = np.asarray(families)
    ids, counts = np.unique(families, return_counts=True)
    order = rng.permutation(len(ids))
    order = order[np.argsort(-counts[order], kind="stable")]
    size = np.zeros(k)
    fold = np.empty(len(families), dtype=int)
    for i in order:
        f = int(np.argmin(size + rng.uniform(0, 1e-6, k)))
        fold[families == ids[i]] = f
        size[f] += counts[i]
    return fold


def cross_validate(K, y, Z=None, families=None, k=10, repeats=10, penalty=50.0, seed=0, strata=None):
    """Repeated k-fold cross-validation.

    With `families` the folds hold out whole families; otherwise they are random.
    With `Z` the model is BKMT; without it the model is kernel BLUP.
    Returns a list of dicts with repeat, fold and the correlation between prediction and phenotype.
    """
    y = np.asarray(y, dtype=float)
    ok = np.nonzero(~np.isnan(y))[0]
    out = []
    for rep in range(repeats):
        fold = family_folds(np.asarray(families)[ok], k, seed + rep) if families is not None else random_folds(len(ok), k, seed + rep, None if strata is None else np.asarray(strata)[ok])
        for f in range(k):
            test, train = ok[fold == f], ok[fold != f]
            if len(test) < 3:
                continue
            if Z is None:
                pred = kernel_blup(K, train, test, y[train])
            else:
                pred = BKMT(penalty=penalty).fit(K, Z, y, train).predict(test)
            out.append({"repeat": rep, "fold": f, "n_test": len(test), "r": float(np.corrcoef(pred, y[test])[0, 1])})
    return out
