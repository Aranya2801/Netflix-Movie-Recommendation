"""Tune every model on the validation split, refit on train+val, score on test.
Repeated over several random session splits.

    python scripts/run_experiments.py            # 5 seeds, ~5 min on a laptop
    python scripts/run_experiments.py --seeds 1  # quick check

Writes everything to results/.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from netflix_rec.data import load_dataset, split_sessions  # noqa: E402
from netflix_rec.evaluation import (  # noqa: E402
    bootstrap_ci, evaluate, genre_matrix, make_holdout, paired_bootstrap_p, session_means,
)
from netflix_rec.models import (  # noqa: E402
    EASE, IALS, AssociationRules, Blend, ContentKNN, ItemKNN, Popularity, Random, RP3beta,
)

OUT = ROOT / "results"
TUNE_METRIC = "NDCG@10"

GRIDS = {
    "Random": (lambda ds: Random(), {}),
    "MostPop": (lambda ds: Popularity(), {}),
    "AssocRules": (lambda ds, **p: AssociationRules(**p),
                   {"min_support": [5, 10, 20, 40, 80], "max_antecedent": [1, 2]}),
    "ItemKNN": (lambda ds, **p: ItemKNN(**p),
                {"k": [10, 25, 50, 110], "shrink": [0, 10, 50, 200, 500, 1000]}),
    "RP3beta": (lambda ds, **p: RP3beta(**p),
                {"alpha": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0], "beta": [0.0, 0.25, 0.5, 0.75], "k": [25, 110]}),
    "EASE": (lambda ds, **p: EASE(**p),
             {"lam": [1, 10, 50, 100, 250, 500, 1000, 2500, 5000, 10000]}),
    "iALS": (lambda ds, **p: IALS(iters=10, **p),
             {"factors": [4, 8, 16, 32], "reg": [1.0, 10.0, 30.0, 100.0], "alpha": [0.5, 1.0, 3.0, 10.0]}),
    "ContentKNN": (lambda ds, **p: ContentKNN(ds.meta, **p),
                   {"k": [10, 30, 110], "other_weight": [0.0, 0.5, 1.0, 2.0, 4.0]}),
}
HYBRID_W = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def grid(params):
    keys = list(params)
    for vals in itertools.product(*(params[k] for k in keys)):
        yield dict(zip(keys, vals))


def score_split(model, holdout, pop, G):
    X_in, targets, group, _ = holdout
    r = evaluate(model, X_in, targets, pop, G)
    per_session = {m: session_means(v, group) for m, v in r["per_session"].items()}
    return per_session, r["catalogue"], r["ranks"]


def run_seed(ds, X, G, seed, log):
    tr, va, te = split_sessions(X.shape[0], seed)
    X_tr, X_trva = X[tr], X[np.concatenate([tr, va])]
    hold_va, hold_te = make_holdout(X[va]), make_holdout(X[te])
    pop_tr = np.asarray(X_tr.sum(0)).ravel()
    pop_trva = np.asarray(X_trva.sum(0)).ravel()

    tuning, best = [], {}
    for name, (make, params) in GRIDS.items():
        best_val, best_p = -1, None
        for p in grid(params):
            model = make(ds, **p).fit(X_tr)
            ps, _, _ = score_split(model, hold_va, pop_tr, G)
            v = ps[TUNE_METRIC].mean()
            tuning.append({"seed": seed, "model": name, "params": json.dumps(p), "val_" + TUNE_METRIC: v})
            if v > best_val:
                best_val, best_p = v, p
        best[name] = best_p
        log(f"  seed {seed}  {name:11s} val {TUNE_METRIC} {best_val:.4f}  {best_p}")

    # hybrid = tuned EASE + tuned ContentKNN, only the blend weight is searched
    make_h = lambda w: Blend(GRIDS["EASE"][0](ds, **best["EASE"]),  # noqa: E731
                             GRIDS["ContentKNN"][0](ds, **best["ContentKNN"]), w=w)
    best_val, best_w = -1, None
    for w in HYBRID_W:
        ps, _, _ = score_split(make_h(w).fit(X_tr), hold_va, pop_tr, G)
        v = ps[TUNE_METRIC].mean()
        tuning.append({"seed": seed, "model": "Hybrid", "params": json.dumps({"w": w}), "val_" + TUNE_METRIC: v})
        if v > best_val:
            best_val, best_w = v, w
    best["Hybrid"] = {"w": best_w}
    log(f"  seed {seed}  {'Hybrid':11s} val {TUNE_METRIC} {best_val:.4f}  w={best_w}")

    rows, session_level = [], {}
    for name in list(GRIDS) + ["Hybrid"]:
        model = make_h(best_w) if name == "Hybrid" else GRIDS[name][0](ds, **best[name])
        t0 = time.time()
        model.fit(X_trva)
        ps, cat, ranks = score_split(model, hold_te, pop_trva, G)
        row = {"seed": seed, "model": name, "params": json.dumps(best[name]),
               "fit_seconds": round(time.time() - t0, 3)}
        row.update({m: v.mean() for m, v in ps.items()})
        row.update(cat)
        rows.append(row)
        session_level[name] = ps
        session_level[name + "/ranks"] = ranks
    session_level["_len"] = hold_te[3]
    session_level["_group"] = hold_te[2]
    return rows, tuning, session_level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    ds = load_dataset()
    X = ds.to_matrix()
    G = genre_matrix(ds.meta)
    print(f"{X.shape[0]} sessions, {X.shape[1]} titles, {int(X.sum())} interactions")

    all_rows, all_tuning, levels = [], [], []
    for seed in range(args.seeds):
        rows, tuning, lvl = run_seed(ds, X, G, seed, print)
        all_rows += rows
        all_tuning += tuning
        levels.append(lvl)

    by_seed = pd.DataFrame(all_rows)
    by_seed.to_csv(OUT / "test_by_seed.csv", index=False, float_format="%.5f")
    pd.DataFrame(all_tuning).to_csv(OUT / "tuning.csv", index=False, float_format="%.5f")

    metrics = ["HR@5", "HR@10", "HR@20", "NDCG@10", "MRR", "Coverage@10", "PopPct@10", "Novelty@10", "ILD@10"]
    g = by_seed.groupby("model", sort=False)[metrics]
    summary = g.mean().join(g.std(), rsuffix="_std")
    summary.to_csv(OUT / "summary.csv", float_format="%.5f")

    # bootstrap CI + significance on seed 0 (one fixed test set)
    lvl = levels[0]
    ci_rows = []
    for name in summary.index:
        m, lo, hi = bootstrap_ci(lvl[name]["NDCG@10"])
        ci_rows.append({"model": name, "NDCG@10": m, "ci_low": lo, "ci_high": hi})
    ci = pd.DataFrame(ci_rows).set_index("model")
    ci.to_csv(OUT / "seed0_bootstrap_ci.csv", float_format="%.5f")

    order = summary["NDCG@10"].sort_values(ascending=False).index.tolist()
    sig = []
    for a, b in [(order[0], order[1]), (order[0], "MostPop"), ("AssocRules", "MostPop"), ("Hybrid", "EASE")]:
        p = paired_bootstrap_p(lvl[a]["NDCG@10"], lvl[b]["NDCG@10"])
        diff = (lvl[a]["NDCG@10"] - lvl[b]["NDCG@10"]).mean()
        sig.append({"a": a, "b": b, "mean_diff_NDCG@10": diff, "p_value": p})
    pd.DataFrame(sig).to_csv(OUT / "significance_seed0.csv", index=False, float_format="%.5f")

    # performance vs. session length, pooled over seeds
    len_rows = []
    for s, lvl in enumerate(levels):
        _, first = np.unique(lvl["_group"], return_index=True)
        L = lvl["_len"][first]
        bucket = pd.cut(L, [1, 2, 3, 5, 8, 100], labels=["2", "3", "4-5", "6-8", "9+"])
        for name in summary.index:
            df = pd.DataFrame({"bucket": bucket, "v": lvl[name]["NDCG@10"]})
            for b, v in df.groupby("bucket", observed=True)["v"]:
                len_rows.append({"seed": s, "model": name, "session_len": b, "NDCG@10": v.mean(), "n": len(v)})
    pd.DataFrame(len_rows).groupby(["model", "session_len"], observed=True).agg(
        NDCG10=("NDCG@10", "mean"), n=("n", "sum")).to_csv(OUT / "by_session_length.csv", float_format="%.5f")

    write_markdown(summary, ci, pd.DataFrame(sig), by_seed)
    print((summary[["HR@10", "NDCG@10", "MRR", "Coverage@10"]].sort_values("NDCG@10", ascending=False)).round(4))


def write_markdown(summary, ci, sig, by_seed):
    s = summary.sort_values("NDCG@10", ascending=False)
    lines = ["| Model | HR@10 | NDCG@10 | MRR | Coverage@10 | Pop. pct@10 | ILD@10 |",
             "|---|---|---|---|---|---|---|"]
    for name, r in s.iterrows():
        lines.append(
            f"| {name} | {r['HR@10']:.3f} ± {r['HR@10_std']:.3f} | {r['NDCG@10']:.3f} ± {r['NDCG@10_std']:.3f} "
            f"| {r['MRR']:.3f} ± {r['MRR_std']:.3f} | {r['Coverage@10']:.2f} | {r['PopPct@10']:.2f} | {r['ILD@10']:.2f} |")
    lines += ["", "Seed-0 NDCG@10 with 95% bootstrap CI (resampling sessions):", "",
              "| Model | NDCG@10 | 95% CI |", "|---|---|---|"]
    for name, r in ci.loc[s.index].iterrows():
        lines.append(f"| {name} | {r['NDCG@10']:.4f} | [{r['ci_low']:.4f}, {r['ci_high']:.4f}] |")
    lines += ["", "Paired bootstrap (seed 0, NDCG@10):", "", "| A | B | mean(A-B) | p |", "|---|---|---|---|"]
    for _, r in sig.iterrows():
        lines.append(f"| {r['a']} | {r['b']} | {r['mean_diff_NDCG@10']:+.4f} | {r['p_value']:.3f} |")
    lines += ["", "Chosen hyper-parameters per seed:", ""]
    for name, g in by_seed.groupby("model", sort=False):
        lines.append(f"- **{name}**: " + "; ".join(g["params"].tolist()))
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
