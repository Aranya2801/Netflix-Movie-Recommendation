import numpy as np

from .base import Recommender


def _zscore_rows(S):
    S = np.asarray(S, dtype=np.float64)
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    return (S - mu) / np.where(sd > 0, sd, 1)


class Blend(Recommender):
    """score = (1 - w) * z(cf) + w * z(content), z = per-session z-score.

    Per-row standardisation because the two models live on completely
    different scales (EASE weights vs cosine sims).
    """

    name = "Hybrid"

    def __init__(self, cf, content, w=0.1):
        self.cf = cf
        self.content = content
        self.w = w

    def fit(self, X):
        self.cf.fit(X)
        self.content.fit(X)
        return self

    def score(self, X):
        return (1 - self.w) * _zscore_rows(self.cf.score(X)) + self.w * _zscore_rows(self.content.score(X))

    def __repr__(self):
        return f"Blend(cf={self.cf!r}, content={self.content.__class__.__name__}, w={self.w})"
