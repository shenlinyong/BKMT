"""Stand-ins used when SciPy is absent, and the loader of the genotype rows shown in Figures 1a and 4a."""

import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

try:
    if os.environ.get("FIG_NO_SCIPY"):
        raise ImportError
    from scipy import stats, optimize  # noqa: F401
except ImportError:

    class _LinReg(tuple):
        pass

    class stats:  # minimal replacements
        @staticmethod
        def linregress(x, y):
            x = np.asarray(x, float)
            y = np.asarray(y, float)
            slope, intercept = np.polyfit(x, y, 1)
            return _LinReg((slope, intercept, float(np.corrcoef(x, y)[0, 1]), np.nan, np.nan))

        @staticmethod
        def gaussian_kde(v):
            v = np.asarray(v, float)
            n = len(v)
            h = v.std(ddof=1) * n ** (-1 / 5)  # Scott's rule, as SciPy
            return lambda xs: np.exp(-0.5 * ((np.asarray(xs)[:, None] - v[None, :]) / h) ** 2).sum(
                1
            ) / (n * h * np.sqrt(2 * np.pi))

        @staticmethod
        def ttest_1samp(d, mu):
            class R:
                pvalue = np.nan

            return R()

    class optimize:
        @staticmethod
        def curve_fit(f, x, y, p0=None):
            x = np.asarray(x, float)
            y = np.asarray(y, float)
            sse = lambda p: float(((f(x, p) - y) ** 2).sum())
            lo, hi = 1.0, 1e6
            grid = np.logspace(np.log10(lo), np.log10(hi), 4001)
            k = int(np.argmin([sse(p) for p in grid]))
            a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
            gr = (np.sqrt(5) - 1) / 2
            for _ in range(200):  # golden-section refinement
                c, d = b - gr * (b - a), a + gr * (b - a)
                if sse(c) < sse(d):
                    b = d
                else:
                    a = c
            return np.array([(a + b) / 2]), None


class _Geno:
    """Rows of the genotype matrix that the figures use (SNP-major, 0/1/2)."""

    def __init__(self):
        name = "geno_rows.npz"
        z = np.load(name if os.path.exists(name) else os.path.join(HERE, name))
        self.pos = {int(i): k for k, i in enumerate(z["index"])}
        self.rows = z["rows"]

    def __getitem__(self, key):
        idx = range(*key.indices(10**9)) if isinstance(key, slice) else list(key)
        return self.rows[[self.pos[int(i)] for i in idx]]


def geno():
    return _Geno()
