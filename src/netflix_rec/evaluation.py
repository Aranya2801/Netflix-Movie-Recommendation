"""Leave-one-out evaluation on held-out sessions.

Every evaluation session with >= 2 titles is expanded into one case per title:
that title is hidden and the model sees the rest. (I started with one random
hidden title per session, but with ~600 validation sessions the tuning was
too noisy - hiding every position uses all the data and removes the
randomness of which item gets picked.)

The model ranks all titles not already in the input; we record the rank of
the hidden one. Ties are broken pessimistically (target goes after every item
with an equal score) so a model returning a constant can't get lucky.

Cases from the same session are not independent, so confidence intervals
bootstrap over sessions, not cases.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import scipy.sparse as sp


def make_holdout(X: sp.csr_matrix):
    """Returns (X_in, targets, session_id, session_len), one row per case."""
    X = sp.csr_matrix(X)
    rows, cols, targets, group, length = [], [], [], [], []
    case = 0
    for r in range(X.shape[0]):
        items = X.indices[X.indptr[r]:X.indptr[r + 1]]
        if len(items) < 2:
            continue
        for t in items:
            rest = items[items != t]
            rows.extend([case] * len(rest))
            cols.extend(rest)
            targets.append(t)
            group.append(r)
            length.append(len(items))
            case += 1
    X_in = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(case, X.shape[1]))
    return X_in, np.array(targets), np.array(group), np.array(length)


def session_means(x, group):
    """Average per-case values within each session -> one value per session."""
    _, inv = np.unique(group, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    return sums / np.bincount(inv)


def target_ranks(S: np.ndarray, X_in: sp.csr_matrix, targets: np.ndarray) -> np.ndarray:
    S = np.array(S, dtype=np.float64)
    S[X_in.nonzero()] = -np.inf
    t_score = S[np.arange(len(targets)), targets][:, None]
    ahead = (S > t_score).sum(1) + (S == t_score).sum(1) - 1
    return ahead + 1


def top_k(S, X_in, k):
    S = np.array(S, dtype=np.float64)
    S[X_in.nonzero()] = -np.inf
    top = np.argpartition(-S, kth=k, axis=1)[:, :k]
    order = np.take_along_axis(S, top, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(top, order, axis=1)


def genre_matrix(meta) -> np.ndarray:
    genres = sorted({g for gs in meta["genres"] for g in gs})
    return np.array([[g in gs for g in genres] for gs in meta["genres"]], dtype=bool)


def intra_list_diversity(lists: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Mean pairwise genre Jaccard distance inside each list."""
    inter = G.astype(int) @ G.T.astype(int)
    sizes = G.sum(1)
    union = sizes[:, None] + sizes[None, :] - inter
    D = 1 - inter / np.maximum(union, 1)
    out = np.empty(len(lists))
    for r, lst in enumerate(lists):
        pairs = list(combinations(lst, 2))
        out[r] = np.mean([D[a, b] for a, b in pairs])
    return out


def evaluate(model, X_in, targets, item_pop, G, ks=(5, 10, 20)) -> dict:
    """Per-session metric arrays + catalogue-level numbers."""
    S = model.score(X_in)
    ranks = target_ranks(S, X_in, targets)
    res = {}
    for k in ks:
        hit = ranks <= k
        res[f"HR@{k}"] = hit.astype(float)
        res[f"NDCG@{k}"] = np.where(hit, 1 / np.log2(ranks + 1), 0.0)
    res["MRR"] = 1 / ranks

    lists = top_k(S, X_in, 10)
    # self-information of recommended items; +1 smoothing for titles unseen in training
    p = (item_pop + 1) / (item_pop.sum() + len(item_pop))
    res["Novelty@10"] = (-np.log2(p[lists])).mean(1)
    # popularity percentile of what gets recommended (1.0 = most popular item)
    pct = item_pop.argsort().argsort() / (len(item_pop) - 1)
    res["PopPct@10"] = pct[lists].mean(1)
    res["ILD@10"] = intra_list_diversity(lists, G)
    catalogue = {"Coverage@10": len(np.unique(lists)) / len(item_pop)}
    return {"per_session": res, "catalogue": catalogue, "ranks": ranks, "lists": lists}


def bootstrap_ci(x, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_p(a, b, n_boot=5000, seed=0):
    """Two-sided p-value for mean(a - b) == 0 using a paired bootstrap of the
    differences (centred under the null)."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(1) - d.mean()
    return float((np.abs(boot) >= abs(d.mean())).mean())
