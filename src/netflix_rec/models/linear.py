import numpy as np
import scipy.sparse as sp

from .base import Recommender


class EASE(Recommender):
    """Embarrassingly Shallow Autoencoder (Steck, WWW 2019).

    Closed form: B = I - P diagMat(1 / diag(P)), P = (X^T X + lambda I)^-1,
    with the diagonal of B forced to zero. With ~110 items the inverse is
    instant, which is the main reason it's in here.
    """

    name = "EASE"

    def __init__(self, lam=100.0):
        self.lam = lam

    def fit(self, X):
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = -P / np.diag(P)[None, :]
        np.fill_diagonal(B, 0)
        self.B_ = B
        return self

    def score(self, X):
        return X @ self.B_


class IALS(Recommender):
    """Implicit ALS (Hu, Koren, Volinsky 2008), vectorised.

    New sessions are folded in with one least-squares step against the fixed
    item factors, same as the user update during training.
    """

    name = "iALS"

    def __init__(self, factors=32, reg=0.1, alpha=10.0, iters=15, seed=0):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iters = iters
        self.seed = seed

    def _solve(self, R, Y):
        # rows of R are binary preference vectors; returns factors for each row
        f = Y.shape[1]
        YtY = Y.T @ Y
        YY = np.einsum("if,ig->ifg", Y, Y).reshape(len(Y), f * f)
        A = (R @ YY).reshape(-1, f, f) * self.alpha
        A += YtY + self.reg * np.eye(f)
        b = (1 + self.alpha) * (R @ Y)
        return np.linalg.solve(A, b[..., None])[..., 0]

    def fit(self, X):
        X = sp.csr_matrix(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        self.V_ = rng.normal(scale=0.1, size=(X.shape[1], self.factors))
        Xt = X.T.tocsr()
        for _ in range(self.iters):
            U = self._solve(X, self.V_)
            self.V_ = self._solve(Xt, U)
        return self

    def score(self, X):
        U = self._solve(sp.csr_matrix(X, dtype=np.float64), self.V_)
        return U @ self.V_.T
