"""Dataset audit: cleaning log, basic stats, and two checks on whether the
co-occurrence structure looks like real viewing behaviour.

    python scripts/analyze_data.py

Writes results/data_audit.json, results/cleaning_log.csv,
results/franchise_lift.csv and results/pair_stats.csv.
"""
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from netflix_rec.data import clean_title, load_dataset, read_raw  # noqa: E402

OUT = ROOT / "results"

# Pairs where a real audience would obviously co-watch (same franchise / sequel).
FRANCHISE_PAIRS = [
    ("The Lord of the Rings: The Fellowship of the Ring", "The Lord of the Rings: The Two Towers"),
    ("The Lord of the Rings: The Fellowship of the Ring", "The Lord of the Rings: The Return of the King"),
    ("The Lord of the Rings: The Two Towers", "The Lord of the Rings: The Return of the King"),
    ("Star Wars: Episode IV - A New Hope", "Star Wars: Episode V - The Empire Strikes Back"),
    ("Star Wars: Episode V - The Empire Strikes Back", "Star Wars: Episode VI - Return of the Jedi"),
    ("Star Wars: Episode IV - A New Hope", "Star Wars: Episode VI - Return of the Jedi"),
    ("The Godfather", "The Godfather: Part II"),
    ("Harry Potter 1", "Harry Potter 2"),
    ("The Dark Knight", "The Dark Knight Rises"),
    ("Alien", "Aliens"),
    ("Avengers: Infinity War", "Avengers: Endgame"),
    ("Once Upon a Time in the West", "Once Upon a Time in America"),
]


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def main():
    OUT.mkdir(exist_ok=True)
    raw = read_raw()
    ds = load_dataset()
    X = ds.to_matrix().astype(np.float64)
    N = X.shape[0]

    # cleaning log
    raw_counts = Counter(t for row in raw for t in row)
    log = []
    for tok, c in sorted(raw_counts.items(), key=lambda kv: -kv[1]):
        new = clean_title(tok)
        if new != tok:
            log.append({"raw": tok, "cleaned": new if new else "(dropped)", "count": c})
    pd.DataFrame(log).to_csv(OUT / "cleaning_log.csv", index=False)

    pop = np.asarray(X.sum(0)).ravel()
    lengths = np.asarray(X.sum(1)).ravel()
    order = np.argsort(-pop)
    audit = {
        "raw_rows": len(raw),
        "raw_distinct_tokens": len(raw_counts),
        "sessions_after_cleaning": int(N),
        "titles_after_cleaning": int(ds.n_items),
        "interactions": int(X.sum()),
        "tokens_changed_by_cleaning": len(log),
        "duplicate_titles_removed_within_session": int(sum(len(r) for r in raw) - X.sum()
                                                       - sum(raw_counts[t] for t in raw_counts if clean_title(t) is None)),
        "mean_session_length": float(lengths.mean()),
        "median_session_length": float(np.median(lengths)),
        "single_title_sessions_pct": float((lengths == 1).mean() * 100),
        "density_pct": float(X.sum() / (N * ds.n_items) * 100),
        "top10_share_of_interactions_pct": float(pop[order[:10]].sum() / pop.sum() * 100),
        "gini_item_popularity": gini(pop),
        "top5_titles": {ds.items[i]: int(pop[i]) for i in order[:5]},
    }

    # pairwise lift and genre similarity
    C = (X.T @ X).toarray()
    G = np.array([[g in gs for g in sorted({g for gs in ds.meta["genres"] for g in gs})]
                  for gs in ds.meta["genres"]], dtype=float)
    inter = G @ G.T
    jac = inter / (G.sum(1)[:, None] + G.sum(1)[None, :] - inter)
    rows = []
    for a, b in combinations(range(ds.n_items), 2):
        exp = pop[a] * pop[b] / N
        if exp < 5:  # too rare to say anything
            continue
        rows.append({"a": ds.items[a], "b": ds.items[b], "co": int(C[a, b]), "expected": exp,
                     "lift": C[a, b] / exp, "genre_jaccard": jac[a, b]})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / "pair_stats.csv", index=False, float_format="%.4f")
    rho, p_rho = spearmanr(pairs["genre_jaccard"], pairs["lift"])
    audit["pairs_tested"] = len(pairs)
    audit["spearman_genre_vs_lift"] = {"rho": float(rho), "p": float(p_rho)}

    lift_all = pairs["lift"].to_numpy()
    fr = []
    for a, b in FRANCHISE_PAIRS:
        i, j = ds.item_index[a], ds.item_index[b]
        exp = pop[i] * pop[j] / N
        lift = C[i, j] / exp
        fr.append({"a": a, "b": b, "co": int(C[i, j]), "expected": round(exp, 2), "lift": round(lift, 3),
                   "lift_percentile_among_all_pairs": round(float((lift_all < lift).mean() * 100), 1)})
    fr = pd.DataFrame(fr)
    fr.to_csv(OUT / "franchise_lift.csv", index=False)
    fr_in = fr[fr["expected"] >= 5]
    _, p_mw = mannwhitneyu(fr_in["lift"], lift_all, alternative="greater")
    audit["franchise_pairs"] = {"n": int(len(fr_in)), "median_lift": float(fr_in["lift"].median()),
                                "median_lift_all_pairs": float(np.median(lift_all)),
                                "mannwhitney_p_greater": float(p_mw)}

    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(fr.to_string(index=False))


if __name__ == "__main__":
    main()
