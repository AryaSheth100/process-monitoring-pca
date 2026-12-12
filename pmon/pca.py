"""PCA-based multivariate statistical process monitoring (MSPC).

Train on normal operating data. Then for each new sample:

* **Hotelling's T²** measures how far the sample is from normal *within*
  the PCA model plane (an unusually large variation that still follows the
  normal correlation structure).
* **Q / SPE** (squared prediction error) measures the distance *off* the
  plane: the sample breaks the normal correlations between variables, the
  typical signature of a sensor fault.

Control limits:
  T²_lim = k (n-1)(n+1) / (n (n-k)) * F_alpha(k, n-k)
  Q_lim  from Jackson & Mudholkar's approximation using the residual eigenvalues

Contribution plots then point at the variables that drive an alarm.
Dynamic PCA (Ku, Storer & Georgakakis 1995) augments each sample with
lagged copies of itself to capture autocorrelation.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


def lagged(X, lags):
    """Stack [x(k), x(k-1), ..., x(k-lags)] row-wise (drops the first `lags` rows)."""
    if lags == 0:
        return X
    n = X.shape[0]
    return np.hstack([X[lags - l:n - l] for l in range(lags + 1)])


@dataclass
class MonitorResult:
    T2: np.ndarray
    Q: np.ndarray
    T2_lim: float
    Q_lim: float

    @property
    def alarms(self):
        return (self.T2 > self.T2_lim) | (self.Q > self.Q_lim)


class PCAMonitor:
    def __init__(self, n_components=None, var_explained=0.90, alpha=0.01, lags=0):
        self.k_fixed = n_components
        self.var_explained = var_explained
        self.alpha = alpha
        self.lags = lags

    def fit(self, X):
        X = lagged(np.asarray(X, dtype=float), self.lags)
        n, m = X.shape
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0, ddof=1)
        Z = (X - self.mean_) / self.std_
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = s ** 2 / (n - 1)                      # eigenvalues of the correlation matrix
        if self.k_fixed is None:
            k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.var_explained) + 1)
        else:
            k = self.k_fixed
        self.k_ = k
        self.P_ = Vt[:k].T                          # loadings, m x k
        self.lam_ = lam
        self.n_ = n
        a = self.alpha
        self.T2_lim_ = k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(1 - a, k, n - k)
        th = [np.sum(lam[k:] ** i) for i in (1, 2, 3)]
        h0 = 1 - 2 * th[0] * th[2] / (3 * th[1] ** 2)
        ca = stats.norm.ppf(1 - a)
        self.Q_lim_ = th[0] * (ca * np.sqrt(2 * th[1] * h0 ** 2) / th[0] + 1
                               + th[1] * h0 * (h0 - 1) / th[0] ** 2) ** (1 / h0)
        return self

    def _scale(self, X):
        X = lagged(np.asarray(X, dtype=float), self.lags)
        return (X - self.mean_) / self.std_

    def scores(self, X):
        return self._scale(X) @ self.P_

    def monitor(self, X):
        Z = self._scale(X)
        T = Z @ self.P_
        T2 = np.sum(T ** 2 / self.lam_[:self.k_], axis=1)
        E = Z - T @ self.P_.T
        Q = np.sum(E ** 2, axis=1)
        pad = self.lags
        if pad:  # align with the original sample index
            T2 = np.concatenate([np.full(pad, np.nan), T2])
            Q = np.concatenate([np.full(pad, np.nan), Q])
        return MonitorResult(T2, Q, self.T2_lim_, self.Q_lim_)

    def contributions(self, x):
        """Per-variable contributions to Q and T² for one sample (current-time block only
        when lags > 0). Q contribution = residual², T² contribution following Miller et al."""
        z = self._scale(np.atleast_2d(x))[-1]
        t = z @ self.P_
        e = z - self.P_ @ t
        cQ = e ** 2
        cT = np.sum((t / self.lam_[:self.k_]) * self.P_ * z[:, None], axis=1)
        m = len(self.mean_) // (self.lags + 1)
        return cQ[:m], cT[:m]


def detection_stats(alarms, labels, persistence=3):
    """False-alarm rate before the fault, detection rate after it, and detection
    delay (samples until `persistence` consecutive alarms)."""
    alarms = np.asarray(alarms, dtype=bool)
    labels = np.asarray(labels, dtype=bool)
    valid = ~np.isnan(alarms.astype(float))
    far = alarms[~labels & valid].mean() if np.any(~labels) else np.nan
    dr = alarms[labels & valid].mean() if np.any(labels) else np.nan
    delay = np.nan
    if np.any(labels):
        start = int(np.argmax(labels))
        run = 0
        for i in range(start, len(alarms)):
            run = run + 1 if alarms[i] else 0
            if run >= persistence:
                delay = i - start - persistence + 1
                break
    return {"false_alarm_rate": far, "detection_rate": dr, "delay": delay}
