"""Figures for the README / report. Run after analyze_data.py and run_experiments.py.

    python scripts/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from netflix_rec.data import load_dataset  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2 = "#b5b5b5", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def fig_data():
    ds = load_dataset()
    X = ds.to_matrix()
    pop = np.sort(np.asarray(X.sum(0)).ravel())[::-1]
    lengths = np.asarray(X.sum(1)).ravel().astype(int)

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    a.bar(np.arange(1, len(pop) + 1), pop, width=0.8, color=BLUE)
    a.set_title("Title popularity (sessions containing title)")
    a.set_xlabel("title rank")
    a.set_ylabel("sessions")
    share = pop[:10].sum() / pop.sum()
    a.text(0.97, 0.92, f"top 10 titles = {share:.0%} of all views", transform=a.transAxes,
           ha="right", color=INK)

    counts = np.bincount(np.minimum(lengths, 15))[1:]
    b.bar(np.arange(1, 16), counts, width=0.8, color=BLUE)
    b.set_xticks([1, 5, 10, 15], ["1", "5", "10", "15+"])
    b.set_title("Session length")
    b.set_xlabel("titles in session")
    b.set_ylabel("sessions")
    fig.savefig(FIG / "data_overview.png")
    plt.close(fig)


def fig_results():
    s = pd.read_csv(RES / "summary.csv", index_col=0).sort_values("NDCG@10")
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    colors = [GREY if m in ("Random", "ContentKNN", "MostPop") else BLUE for m in s.index]
    y = np.arange(len(s))
    ax.barh(y, s["NDCG@10"], xerr=s["NDCG@10_std"], color=colors, height=0.62,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(y, s.index)
    for yi, v in zip(y, s["NDCG@10"]):
        ax.text(v + 0.006, yi, f"{v:.3f}", va="center", color=INK, fontsize=8.5)
    ax.set_xlim(0, s["NDCG@10"].max() * 1.18)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("NDCG@10 on held-out sessions (mean ± sd over 5 splits)")
    ax.set_title("Leave-one-out next-title prediction")
    fig.savefig(FIG / "results_ndcg.png")
    plt.close(fig)


def fig_tradeoff():
    s = pd.read_csv(RES / "summary.csv", index_col=0)
    s = s.drop(index=[m for m in ("Random", "ContentKNN") if m in s.index])
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.scatter(s["Coverage@10"], s["NDCG@10"], s=46, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    offsets = {"Hybrid": (6, -10), "EASE": (6, 3)}
    for m, r in s.iterrows():
        ax.annotate(m, (r["Coverage@10"], r["NDCG@10"]), xytext=offsets.get(m, (6, 3)),
                    textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlabel("catalogue coverage of top-10 lists")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Accuracy vs. how much of the catalogue gets recommended")
    ax.set_xlim(0.1, 0.72)
    fig.savefig(FIG / "accuracy_vs_coverage.png")
    plt.close(fig)


def fig_session_length():
    d = pd.read_csv(RES / "by_session_length.csv")
    order = ["2", "3", "4-5", "6-8", "9+"]
    models = [("RP3beta", BLUE), ("EASE", ORANGE), ("AssocRules", AQUA), ("MostPop", YELLOW)]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = np.arange(len(order))
    nudge = {"RP3beta": 5, "AssocRules": -5}  # their end points nearly touch
    for m, c in models:
        v = d[d.model == m].set_index("session_len").loc[order, "NDCG10"]
        ax.plot(x, v, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=m)
        ax.annotate(m, (x[-1], v.iloc[-1]), xytext=(7, nudge.get(m, 0)), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, order)
    ax.set_xlim(-0.2, len(order) + 0.1)
    ax.set_xlabel("session length (titles, incl. the hidden one)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Does more context help?")
    ax.legend(loc="lower right", ncol=2, fontsize=8)
    fig.savefig(FIG / "by_session_length.png")
    plt.close(fig)


def fig_ease_lambda():
    t = pd.read_csv(RES / "tuning.csv")
    t = t[t.model == "EASE"].copy()
    t["lam"] = t["params"].map(lambda p: json.loads(p)["lam"])
    g = t.groupby("lam")["val_NDCG@10"]
    m, sd = g.mean(), g.std()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.fill_between(m.index, m - sd, m + sd, color=BLUE, alpha=0.15, lw=0)
    ax.plot(m.index, m.values, color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("L2 penalty λ (log scale)")
    ax.set_ylabel("validation NDCG@10")
    ax.set_title("EASE: sensitivity to λ (mean ± sd, 5 splits)")
    fig.savefig(FIG / "ease_lambda.png")
    plt.close(fig)


def fig_lift():
    p = pd.read_csv(RES / "pair_stats.csv")
    fr = pd.read_csv(RES / "franchise_lift.csv")
    fr = fr[fr["expected"] >= 5]
    audit = json.loads((RES / "data_audit.json").read_text())
    rng = np.random.default_rng(0)
    jit = rng.uniform(-0.012, 0.012, len(p))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.scatter(p["genre_jaccard"] + jit, p["lift"], s=9, color=GREY, alpha=0.6, lw=0, label="all title pairs")
    # pair_stats stores pairs in alphabetical order, franchise list doesn't
    wanted = {frozenset(ab) for ab in zip(fr["a"], fr["b"])}
    pf = p[[frozenset(ab) in wanted for ab in zip(p["a"], p["b"])]]
    ax.scatter(pf["genre_jaccard"], pf["lift"], s=42, color=ORANGE, edgecolor="white", linewidth=1.5,
               zorder=3, label="same franchise / sequel")
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.text(0.86, 0.97, "dashed line = independence (lift 1)", transform=ax.get_yaxis_transform(), ha="right",
            va="top", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlabel("genre overlap (Jaccard)")
    ax.set_ylabel("co-occurrence lift (log)")
    rho = audit["spearman_genre_vs_lift"]["rho"]
    ax.set_title(f"Genre similarity barely predicts co-watching (Spearman ρ = {rho:.2f})")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(FIG / "lift_vs_genre.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_data()
    fig_results()
    fig_tradeoff()
    fig_session_length()
    fig_ease_lambda()
    fig_lift()
    print("figures written to", FIG)
