"""The BKMT model: ridge regression on auxiliary traits plus kernel BLUP of the residual."""
import numpy as np
from scipy import optimize


def adjust(y, covariates):
    """Residuals of y after least-squares regression on covariates (an intercept is added).

    Missing values in y stay missing.
    """
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(y)), np.asarray(covariates, dtype=float)])
    ok = ~np.isnan(y)
    beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return y - X @ beta


def reml_h2(K, y):
    """REML estimate of the share of variance explained by kernel K (intercept-only model)."""
    n = len(y)
    P = np.eye(n) - 1.0 / n
    vals, vecs = np.linalg.eigh(P @ K @ P)
    keep = np.arange(n) > 0  # drop the null direction of the intercept
    vals = np.clip(vals[keep], 0, None)
    u = (vecs[:, keep].T @ (y - y.mean())) ** 2

    def neg_ll(h2):
        d = h2 * vals + (1 - h2)
        return np.log(d).sum() + (n - 1) * np.log((u / d).sum())

    res = optimize.minimize_scalar(neg_ll, bounds=(1e-4, 0.999), method="bounded")
    return float(res.x)


def kernel_blup(K, train, test, y_train, h2=None):
    """BLUP of test samples from training phenotypes with kernel K."""
    train = np.asarray(train)
    test = np.asarray(test)
    Ktt = K[np.ix_(train, train)]
    if h2 is None:
        h2 = reml_h2(Ktt, y_train)
    lam = (1 - h2) / h2
    mu = y_train.mean()
    alpha = np.linalg.solve(Ktt + lam * np.eye(len(train)), y_train - mu)
    return mu + K[np.ix_(test, train)] @ alpha


class BKMT:
    """Block-kernel multi-trait prediction.

    The target trait is modelled as  y = Z b + g + e.
    Z holds auxiliary traits recorded on every individual (for example body measurements),
    b is estimated by ridge regression, and g is predicted by BLUP with the block kernel K.

    Parameters
    ----------
    penalty : float
        Ridge penalty on the standardised auxiliary traits.
    h2 : float or None
        Variance ratio for the kernel part. If None it is estimated by REML in the training set.
    """

    def __init__(self, penalty=50.0, h2=None):
        self.penalty = penalty
        self.h2 = h2

    def fit(self, K, Z, y, train):
        train = np.asarray(train)
        Z = np.asarray(Z, dtype=float)
        self.K_ = K
        self.train_ = train
        self.mean_ = np.nanmean(Z[train], axis=0)
        self.sd_ = np.nanstd(Z[train], axis=0)
        self.sd_[self.sd_ == 0] = 1
        Zs = self._scale(Z)
        Zt = Zs[train]
        yt = np.asarray(y, dtype=float)[train]
        self.intercept_ = yt.mean()
        self.coef_ = np.linalg.solve(Zt.T @ Zt + self.penalty * np.eye(Z.shape[1]), Zt.T @ (yt - self.intercept_))
        self.resid_ = yt - self.intercept_ - Zt @ self.coef_
        self.h2_ = self.h2 if self.h2 is not None else reml_h2(K[np.ix_(train, train)], self.resid_)
        self.Zs_ = Zs
        return self

    def _scale(self, Z):
        return np.nan_to_num((Z - self.mean_) / self.sd_)  # missing values are set to the mean

    def predict(self, test, return_parts=False):
        """Predict the target trait of `test` individuals (indices into K and Z)."""
        test = np.asarray(test)
        state = self.intercept_ + self.Zs_[test] @ self.coef_
        genetic = kernel_blup(self.K_, self.train_, test, self.resid_, h2=self.h2_)
        return (state, genetic) if return_parts else state + genetic
