import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from netflix_rec.data import clean_sessions, clean_title, load_dataset, split_sessions  # noqa: E402
from netflix_rec.evaluation import make_holdout, paired_bootstrap_p, session_means, target_ranks  # noqa: E402
from netflix_rec.models import (  # noqa: E402
    EASE, IALS, AssociationRules, Blend, ContentKNN, ItemKNN, Popularity, Random, RP3beta,
)


@pytest.fixture(scope="module")
def ds():
    return load_dataset()


@pytest.fixture
def toy():
    # items 0,1 always together, 2,3 always together, 4 alone
    rows = [[0, 1], [0, 1], [0, 1, 4], [2, 3], [2, 3], [2, 3], [4]]
    r = [i for i, s in enumerate(rows) for _ in s]
    c = [j for s in rows for j in s]
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), 5))


def test_cleaning():
    assert clean_title("inception") == "Inception"
    assert clean_title("  Vertigo ") == "Vertigo"
    assert clean_title("whole wheat Star Wars: Episode V - The Empire Strikes Back") == \
        "Star Wars: Episode V - The Empire Strikes Back"
    assert clean_title("The Green Mile Whiplash") is None
    # duplicates collapse after normalisation, order kept
    assert clean_sessions([["psycho", "Psycho", "Alien"]]) == [["Psycho", "Alien"]]


def test_dataset_shape(ds):
    assert ds.n_items == 111
    assert len(ds.sessions) == 7463
    X = ds.to_matrix()
    assert X.max() == 1
    assert X.sum() == sum(len(s) for s in ds.sessions)


def test_split_is_partition():
    tr, va, te = split_sessions(1000, seed=3)
    allidx = np.concatenate([tr, va, te])
    assert len(allidx) == 1000 and len(np.unique(allidx)) == 1000
    assert len(te) == 200 and len(va) == 100


def test_holdout_one_case_per_item(toy):
    X_in, targets, group, length = make_holdout(toy)
    # 6 sessions have >= 2 items: 2+2+3+2+2+2 = 13 cases
    assert X_in.shape[0] == 13
    assert (np.asarray(X_in.sum(1)).ravel() == length - 1).all()
    assert all(X_in[i, t] == 0 for i, t in enumerate(targets))


def test_ranks_pessimistic_ties():
    S = np.array([[1.0, 1.0, 1.0, 0.0]])
    X_in = sp.csr_matrix((1, 4))
    # target 0 ties with 1 and 2 -> rank 3, not 1
    assert target_ranks(S, X_in, np.array([0]))[0] == 3


@pytest.mark.parametrize("model", [
    ItemKNN(k=None, shrink=0), RP3beta(alpha=1, beta=0, k=None), EASE(lam=1.0),
    AssociationRules(min_support=1), IALS(factors=4, reg=0.1, alpha=10, iters=20),
])
def test_models_learn_toy_structure(model, toy):
    model.fit(toy)
    q = sp.csr_matrix(([1.0], ([0], [0])), shape=(1, 5))  # session = {item 0}
    rec = model.recommend(q, k=1)[0, 0]
    assert rec == 1, f"{model} recommended {rec}"


def test_recommend_excludes_seen(toy):
    m = Popularity().fit(toy)
    q = sp.csr_matrix(([1.0, 1.0], ([0, 0], [0, 2])), shape=(1, 5))
    rec = m.recommend(q, k=3)[0]
    assert 0 not in rec and 2 not in rec


def test_ease_diagonal_zero(toy):
    m = EASE(lam=10).fit(toy)
    assert np.allclose(np.diag(m.B_), 0)


def test_content_and_blend_run(ds):
    X = ds.to_matrix()[:500]
    c = ContentKNN(ds.meta).fit(X)
    assert np.allclose(np.diag(c.W_), 0)
    b = Blend(EASE(lam=100), ContentKNN(ds.meta), w=0.0).fit(X)
    e = EASE(lam=100).fit(X)
    q = X[:20]
    # w = 0 must reproduce the CF ranking exactly
    assert (b.recommend(q, k=5) == e.recommend(q, k=5)).all()


def test_random_is_reproducible(toy):
    a = Random(seed=1).fit(toy).score(toy[:3])
    b = Random(seed=1).fit(toy).score(toy[:3])
    assert np.array_equal(a, b)


def test_session_means_and_pvalue():
    x = np.array([1.0, 0.0, 1.0, 1.0])
    g = np.array([5, 5, 7, 7])
    assert np.allclose(session_means(x, g), [0.5, 1.0])
    a = np.ones(200)
    assert paired_bootstrap_p(a, a) == 1.0
    assert paired_bootstrap_p(a, np.zeros(200)) < 0.01
