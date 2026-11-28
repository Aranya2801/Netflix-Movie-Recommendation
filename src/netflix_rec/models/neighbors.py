import numpy as np
import scipy.sparse as sp

from .base import Recommender, keep_topk


class ItemKNN(Recommender):
    """Item-item cosine on co-occurrence counts, with shrinkage
    (sim = c_ij / (sqrt(n_i n_j) + shrink)) and top-k neighbour pruning."""

    name = "ItemKNN"

    def __init__(self, k=50, shrink=10.0):
        self.k = k
        self.shrink = shrink

    def fit(self, X):
        X = X.astype(np.float64)
        C = (X.T @ X).toarray()
        n = np.diag(C).copy()
        # max(.,1e-9): a title can be missing from a training split (n = 0)
        W = C / np.maximum(np.sqrt(np.outer(n, n)) + self.shrink, 1e-9)
        np.fill_diagonal(W, 0)
        self.W_ = keep_topk(W, self.k)
        return self

    def score(self, X):
        return X @ self.W_


class RP3beta(Recommender):
    """Random walk item->session->item, transition probs raised to alpha,
    penalised by target popularity^beta (Paudel et al., 2017)."""

    name = "RP3beta"

    def __init__(self, alpha=1.0, beta=0.5, k=100):
        self.alpha = alpha
        self.beta = beta
        self.k = k

    def fit(self, X):
        X = sp.csr_matrix(X, dtype=np.float64)
        # session -> item and item -> session transition matrices
        P_ui = sp.diags(1 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
        P_iu = sp.diags(1 / np.maximum(np.asarray(X.sum(0)).ravel(), 1)) @ X.T
        P_ui = P_ui.power(self.alpha)
        P_iu = P_iu.power(self.alpha)
        W = (P_iu @ P_ui).toarray()
        pop = np.maximum(np.asarray(X.sum(0)).ravel(), 1)
        W = W / pop[None, :] ** self.beta
        np.fill_diagonal(W, 0)
        self.W_ = keep_topk(W, self.k)
        return self

    def score(self, X):
        return X @ self.W_


class ContentKNN(Recommender):
    """Item-item similarity from metadata only (genres, decade, language,
    kind). Doesn't look at the interaction matrix except to know the item set.
    """

    name = "ContentKNN"

    def __init__(self, meta, k=30, genre_weight=1.0, other_weight=0.5):
        self.meta = meta  # DataFrame indexed by title, in item order
        self.k = k
        self.genre_weight = genre_weight
        self.other_weight = other_weight

    def item_features(self):
        m = self.meta
        genres = sorted({g for gs in m["genres"] for g in gs})
        G = np.array([[g in gs for g in genres] for gs in m["genres"]], dtype=float)
        # idf so that "Drama" (on half the catalogue) counts for less than "Western"
        idf = np.log(len(m) / np.maximum(G.sum(0), 1)) + 1
        G = G * idf
        decade = (m["year"] // 10 * 10).astype(str)
        O = np.hstack([
            pd_onehot(decade), pd_onehot(m["language"]), pd_onehot(m["kind"]),
        ])
        F = np.hstack([self.genre_weight * G, self.other_weight * O])
        return F / np.linalg.norm(F, axis=1, keepdims=True)

    def fit(self, X):
        F = self.item_features()
        W = F @ F.T
        np.fill_diagonal(W, 0)
        self.W_ = keep_topk(W, self.k)
        return self

    def score(self, X):
        return X @ self.W_


def pd_onehot(col):
    vals = sorted(set(col))
    return np.array([[v == x for v in vals] for x in col], dtype=float)
