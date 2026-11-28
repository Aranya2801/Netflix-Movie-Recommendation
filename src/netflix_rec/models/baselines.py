from itertools import combinations

import numpy as np

from .base import Recommender


class Random(Recommender):
    """Uniform random scores - the floor everything should beat."""

    name = "Random"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X):
        self.n_items_ = X.shape[1]
        return self

    def score(self, X):
        return np.random.default_rng(self.seed).random((X.shape[0], self.n_items_))


class Popularity(Recommender):
    name = "MostPop"

    def fit(self, X):
        self.pop_ = np.asarray(X.sum(axis=0)).ravel()
        return self

    def score(self, X):
        return np.tile(self.pop_, (X.shape[0], 1))


class AssociationRules(Recommender):
    """Classic market-basket approach: mine rules A -> c with |A| <= 2 and score
    each candidate c by the best confidence among rules whose antecedent is
    contained in the session. Items with no firing rule fall back to popularity
    (tiny weight, only breaks ties).

    I wrote the counting by hand instead of using apriori/fpgrowth - with ~110
    items the full pair/triple count tables fit in memory, and it keeps the
    scoring logic transparent.
    """

    name = "AssocRules"

    def __init__(self, min_support=10, max_antecedent=2):
        self.min_support = min_support  # absolute count, not fraction
        self.max_antecedent = max_antecedent

    def fit(self, X):
        X = X.tocsc().astype(np.float64)
        n = X.shape[1]
        self.pop_ = np.asarray(X.sum(axis=0)).ravel()
        pair = (X.T @ X).toarray()  # pair[a, c] = #sessions with a and c
        conf1 = pair / np.maximum(self.pop_[:, None], 1)
        conf1[pair < self.min_support] = 0
        np.fill_diagonal(conf1, 0)
        self.conf1_ = conf1

        self.conf2_ = None
        if self.max_antecedent >= 2:
            # conf2[a, b, c] = P(c | a, b)
            conf2 = np.zeros((n, n, n), dtype=np.float32)
            Xr = X.tocsr()
            for a in range(n):
                rows = X[:, a].nonzero()[0]
                if len(rows) < self.min_support:
                    continue
                sub = Xr[rows]
                trip = (sub.T @ sub).toarray()  # trip[b, c] = #(a, b, c)
                ab = np.diag(trip).copy()       # #(a, b)
                with np.errstate(divide="ignore", invalid="ignore"):
                    c2 = np.where(ab[:, None] > 0, trip / ab[:, None], 0.0)
                c2[trip < self.min_support] = 0
                c2[a, :] = 0
                c2[:, a] = 0
                np.fill_diagonal(c2, 0)
                conf2[a] = c2
            self.conf2_ = conf2
        return self

    def score(self, X):
        X = X.tocsr()
        S = np.zeros((X.shape[0], len(self.pop_)))
        for r in range(X.shape[0]):
            items = X.indices[X.indptr[r]:X.indptr[r + 1]]
            if len(items) == 0:
                continue
            s = self.conf1_[items].max(axis=0)
            if self.conf2_ is not None and len(items) > 1:
                for a, b in combinations(items, 2):
                    s = np.maximum(s, self.conf2_[a, b])
            S[r] = s
        return S + 1e-6 * self.pop_ / self.pop_.max()
