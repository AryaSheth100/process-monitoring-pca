"""Partial least squares (NIPALS) for soft sensors.

PLS finds latent directions in X that have maximum covariance with y. With
strongly collinear process measurements (temperatures and flows that all
move together), ordinary least squares gives huge, unstable coefficients;
PLS regresses on a few well-determined latent variables instead.
"""

import numpy as np


class PLS:
    def __init__(self, n_components=2, tol=1e-12, max_iter=500):
        self.A = n_components
        self.tol, self.max_iter = tol, max_iter

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y[:, None]
        self.xm, self.xs = X.mean(0), X.std(0, ddof=1)
        self.ym, self.ys = Y.mean(0), Y.std(0, ddof=1)
        E = (X - self.xm) / self.xs
        F = (Y - self.ym) / self.ys
        m, p = X.shape[1], Y.shape[1]
        W, P, Q, T = (np.zeros((m, self.A)), np.zeros((m, self.A)),
                      np.zeros((p, self.A)), np.zeros((X.shape[0], self.A)))
        for a in range(self.A):
            u = F[:, [np.argmax(F.var(0))]]
            for _ in range(self.max_iter):
                w = E.T @ u
                w /= np.linalg.norm(w)
                t = E @ w
                q = F.T @ t / (t.T @ t)
                u_new = F @ q / (q.T @ q)
                if np.linalg.norm(u_new - u) < self.tol * max(1.0, np.linalg.norm(u)):
                    u = u_new
                    break
                u = u_new
            pa = E.T @ t / (t.T @ t)
            E = E - t @ pa.T
            F = F - t @ q.T
            W[:, a], P[:, a], Q[:, a], T[:, a] = w.ravel(), pa.ravel(), q.ravel(), t.ravel()
        self.W, self.P, self.Q, self.T = W, P, Q, T
        self.B = W @ np.linalg.inv(P.T @ W) @ Q.T        # regression coefficients (scaled)
        return self

    def predict(self, X):
        Z = (np.asarray(X, dtype=float) - self.xm) / self.xs
        Y = Z @ self.B * self.ys + self.ym
        return Y.ravel() if Y.shape[1] == 1 else Y

    def vip(self):
        """Variable importance in projection."""
        m = self.W.shape[0]
        ss = np.sum(self.Q ** 2, axis=0) * np.sum(self.T ** 2, axis=0)
        Wn = self.W / np.linalg.norm(self.W, axis=0)
        return np.sqrt(m * (Wn ** 2 @ ss) / ss.sum())


def cross_validate(X, y, max_components, folds=5):
    """Contiguous-block cross-validation RMSE for 1..max_components (time series safe-ish)."""
    n = len(y)
    idx = np.array_split(np.arange(n), folds)
    rmse = []
    for A in range(1, max_components + 1):
        err = []
        for te in idx:
            tr = np.setdiff1d(np.arange(n), te)
            model = PLS(A).fit(X[tr], y[tr])
            err.append((model.predict(X[te]) - y[te]) ** 2)
        rmse.append(np.sqrt(np.mean(np.concatenate(err))))
    return np.array(rmse)
