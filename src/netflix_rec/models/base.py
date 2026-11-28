import numpy as np
import scipy.sparse as sp


class Recommender:
    """Minimal interface. fit() on a binary session x item csr matrix,
    score() returns a dense (n_sessions, n_items) array for new sessions.

    All models here are item-based (or fold in new sessions), so test sessions
    never need to be seen during training.
    """

    name = "base"

    def fit(self, X: sp.csr_matrix):
        raise NotImplementedError

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, X, k=10, exclude_seen=True):
        S = np.asarray(self.score(X), dtype=np.float64)
        if exclude_seen:
            S[X.nonzero()] = -np.inf
        top = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
        order = np.take_along_axis(S, top, axis=1).argsort(axis=1)[:, ::-1]
        return np.take_along_axis(top, order, axis=1)

    def __repr__(self):
        params = {k: v for k, v in self.__dict__.items() if not k.endswith("_") and not k.startswith("_")}
        return f"{self.__class__.__name__}({', '.join(f'{k}={v}' for k, v in params.items())})"


def keep_topk(W: np.ndarray, k: int | None) -> np.ndarray:
    """Zero out everything but the k largest entries in each column.
    Columns = target items, so each target keeps its k best 'neighbours'."""
    if k is None or k >= W.shape[0]:
        return W
    W = W.copy()
    idx = np.argpartition(-W, kth=k, axis=0)[k:, :]
    np.put_along_axis(W, idx, 0.0, axis=0)
    return W
