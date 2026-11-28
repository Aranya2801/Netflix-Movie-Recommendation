"""Small demo: pick a few titles, get recommendations from the models in the study.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from netflix_rec.data import load_dataset  # noqa: E402
from netflix_rec.models import EASE, AssociationRules, ItemKNN, Popularity, RP3beta  # noqa: E402

# hyper-parameters = the values picked most often during tuning (results/summary.md)
MODELS = {
    "RP3beta": lambda: RP3beta(alpha=1.0, beta=0.25, k=110),
    "EASE": lambda: EASE(lam=1000),
    "ItemKNN": lambda: ItemKNN(k=110, shrink=200),
    "Association rules": lambda: AssociationRules(min_support=20, max_antecedent=2),
    "Most popular": lambda: Popularity(),
}

st.set_page_config(page_title="Session-based title recommender", layout="wide")


@st.cache_resource
def load():
    ds = load_dataset()
    X = ds.to_matrix()
    fitted = {name: make().fit(X) for name, make in MODELS.items()}
    return ds, X, fitted


def explain(model, seen_idx, target, ds):
    """Which watched title pushed this one up the most (item-item models only)."""
    W = getattr(model, "W_", None)
    if W is None:
        W = getattr(model, "B_", None)
    if W is None:
        return ""
    contrib = W[seen_idx, target]
    if contrib.max() <= 0:
        return ""
    return ds.items[seen_idx[int(np.argmax(contrib))]]


ds, X, fitted = load()
pop = np.asarray(X.sum(0)).ravel()

st.title("Session-based title recommender")
st.caption(f"{X.shape[0]:,} viewing sessions · {ds.n_items} titles · see docs/report.md for the evaluation")

left, right = st.columns([1, 2], gap="large")
with left:
    picked = st.multiselect("Titles in the current session", ds.items,
                            default=["Interstellar", "Inception"])
    model_name = st.selectbox("Model", list(MODELS), index=0)
    k = st.slider("How many", 5, 20, 10)
    hide_top = st.checkbox("Hide the 10 most popular titles", value=False,
                           help="Popularity dominates this dataset; this shows what's underneath.")

with right:
    if not picked:
        st.info("Pick at least one title.")
    else:
        seen = np.array(ds.encode(picked))
        x = sp.csr_matrix((np.ones(len(seen)), (np.zeros(len(seen)), seen)), shape=(1, ds.n_items))
        model = fitted[model_name]
        scores = np.asarray(model.score(x), dtype=float).ravel()
        scores[seen] = -np.inf
        if hide_top:
            scores[np.argsort(-pop)[:10]] = -np.inf
        top = np.argsort(-scores)[:k]
        rows = []
        for rank, i in enumerate(top, 1):
            m = ds.meta.iloc[i]
            rows.append({
                "#": rank,
                "title": m["full_title"],
                "year": int(m["year"]),
                "genres": ", ".join(m["genres"]),
                "because of": explain(model, seen, i, ds),
                "sessions": int(pop[i]),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("'because of' = the selected title with the largest item-item weight towards the "
                   "recommendation. Empty for popularity and rule-based scoring.")

with st.expander("Why do some recommendations look unrelated?"):
    st.markdown(
        "The co-occurrence patterns in this file don't behave like real viewing data. Genre overlap "
        "barely predicts which titles appear together, and sequels aren't watched together any more "
        "than chance would suggest. The report (section 2) traces the file back to a relabelled "
        "grocery-basket dataset. The models learn whatever co-occurrence is in the data, so the "
        "lists are 'correct' for this data even when they look odd for real films."
    )
    st.image(str(ROOT / "figures" / "lift_vs_genre.png"))
