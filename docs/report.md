# Session-based title recommendation on a small viewing log: a data audit and a baseline comparison

Aranya Ghosh

## Abstract

I compare nine recommenders on a small viewing-session log (7,463 sessions, 111 titles). The models are random, most-popular, association rules, ItemKNN, RP3β, EASE, implicit ALS, a metadata-only content model and a content/CF hybrid. The task is leave-one-out next-title prediction, with hyper-parameters tuned on a separate validation split and results averaged over five random session splits. Graph and linear item-item models (RP3β, EASE) do best, at NDCG@10 ≈ 0.25. That is about 11% above popularity, and the difference is significant (paired bootstrap, p < 0.001). The two are statistically tied with each other. A content model built on hand-tagged genre, year and language metadata does only slightly better than random. Adding it to EASE never helps.

While investigating why metadata is useless here, I found that the dataset is very likely a relabelled grocery-basket dataset rather than real viewing data. Three things point that way: grocery words are left over inside some titles, item frequencies match a public market-basket file almost one-to-one, and sequels don't co-occur more than chance. I think this is the more useful result. A recommender that scores well on this file has learned shopping-basket structure with film names on it.

## 1. Data

`data/raw/Netflix_Movie_Recommendation.xlsx` has 7,466 rows. Each row is one session and each cell a title. There is no header, no user id and no timestamp, and the rows are ragged.

**Cleaning** (`src/netflix_rec/data.py`, full log in `results/cleaning_log.csv`). There are 118 distinct raw tokens and 20 of them needed fixing:

- case and whitespace: `inception`, `psycho`, `Vertigo ` and similar;
- typos: `Prision Break` → `Prison Break`;
- shorthand: `crimes of grindelwald` → *Fantastic Beasts: The Crimes of Grindelwald*;
- tokens with extra words glued on: `whole wheat Star Wars: Episode V …`, `extra dark The Silence of the Lambs`, `nonfat The Intouchables`, `hand The Lives of Others`, `The Silence of the Lambs bread`, `sLéon: The Professionalpoo`. I mapped these to the embedded title;
- `The Green Mile Whiplash` (42 occurrences) fuses two titles, so I dropped it rather than guess.

After cleaning there are 111 titles, 7,463 non-empty sessions and 29,198 (session, title) pairs. Mean session length is 3.9 and the median is 3. 23% of sessions contain a single title, and density is 3.5%. Popularity is skewed: the top 10 titles account for 38% of all views, and the Gini coefficient of title popularity is 0.57.

**Metadata.** The file contains titles only, so I hand-tagged every title in `data/titles.csv` with year, genres, original language and kind (film / TV / stand-up). Some labels are ambiguous. "Captain America" could be any of three films, and "The Lord of the Rings" appears separately from the three named parts. I kept these as separate items and noted the guess in `full_title`.

![data](../figures/data_overview.png)

## 2. Where does this data come from?

The cleaning step raised a question: why would a viewing log contain "whole wheat", "extra dark", "nonfat" and "bread"? Those are all grocery modifiers. "sLéon: The Professionalpoo" reads like *shampoo* with *ham* replaced by a film title.

That suggested the well-known *Market Basket Optimisation* dataset (7,501 transactions, 119 products), with each product name string-replaced by a film title. The item frequencies line up almost exactly:

| this file (raw) | count | Market Basket Optimisation | count |
|---|---|---|---|
| The Dark Knight | 1,785 | mineral water | 1,788 |
| Pulp Fiction | 1,338 | eggs | 1,348 |
| LOTR: Fellowship of the Ring | 1,305 | spaghetti | 1,306 |
| LOTR: Return of the King | 1,280 | french fries | 1,282 |
| The Silence of the Lambs | 1,229 | chocolate | 1,229 |

The sizes are also nearly identical: 118 distinct tokens vs 119 products, and 7,466 rows vs 7,501 transactions. The mapping also explains every leftover: *chocolate* → Silence of the Lambs gives "extra dark chocolate" → "extra dark The Silence of the Lambs", *milk* → Intouchables gives "nonfat milk" → "nonfat The Intouchables", and so on.

I couldn't confirm this from an official source, so I tested what it implies: if the labels are arbitrary, film similarity shouldn't explain co-occurrence. `scripts/analyze_data.py` checks this two ways.

1. **Genre vs. lift.** Across the 2,117 title pairs with an expected co-occurrence of at least 5, genre Jaccard overlap and co-occurrence lift have Spearman ρ = 0.06. That is statistically non-zero but tiny.
2. **Sequels.** In real viewing data, sequel pairs are among the strongest associations. Here the median sequel/franchise lift is 1.62, against 1.30 for all pairs (Mann-Whitney one-sided p = 0.075, n = 8). *Fellowship* and *Return of the King* co-occur **less** than independence predicts (lift 0.93). Harry Potter 1/2 is the only franchise pair in the top 5% of lifts.

![lift vs genre](../figures/lift_vs_genre.png)

So the co-occurrence structure isn't film-driven. This doesn't make the dataset worthless. It's still a real basket dataset with real co-occurrence, and the comparison below is valid *for that structure*. But no conclusion about film recommendation should be drawn from it, and the metadata results in section 4 should be read with this in mind.

## 3. Method

**Task.** Given the other titles in a session, predict the hidden one. All 111 titles are candidates except those already in the input.

**Protocol** (`src/netflix_rec/evaluation.py`).

- Sessions are split at random into 70% train, 10% validation and 20% test. All models are item-based or fold in new sessions, so test sessions are never seen during training.
- Every validation or test session with ≥ 2 titles becomes one case per title (hide it, give the rest). This uses every position and removes the noise of picking one random target. I started with one random target per session, and tuning on ~600 validation sessions was visibly unstable.
- Ties are broken pessimistically: the target ranks after every equal-scored item.
- Metrics are averaged within each session first, then across sessions, so long sessions don't dominate.
- Hyper-parameters are grid-searched on validation NDCG@10 (grids in `scripts/run_experiments.py`). The model is then refit on train + validation and scored once on test.
- Everything is repeated for 5 split seeds. I report mean ± sd across seeds, plus a session-level bootstrap CI and a paired bootstrap test on seed 0.

**Models** (`src/netflix_rec/models/`).

| model | idea | tuned |
|---|---|---|
| Random | uniform scores | – |
| MostPop | training popularity | – |
| AssocRules | max confidence over rules A→c, \|A\| ≤ 2, fallback to popularity | min support, max antecedent |
| ItemKNN | shrunk cosine on co-occurrence | k, shrink |
| RP3β | 3-step random walk, popularity-penalised (Paudel et al. 2017) | α, β, k |
| EASE | closed-form linear item autoencoder (Steck 2019) | λ |
| iALS | implicit ALS with confidence weighting (Hu et al. 2008), fold-in | factors, reg, α |
| ContentKNN | cosine on genre (idf), decade, language, kind | k, non-genre weight |
| Hybrid | (1−w)·z(EASE) + w·z(ContentKNN), per-session z-scores | w |

Beyond accuracy I also report catalogue coverage (share of titles appearing in any top-10 list), popularity percentile of recommended titles, novelty (mean self-information) and intra-list genre diversity.

## 4. Results

Test set, mean ± sd over 5 splits (`results/summary.md`):

| Model | HR@10 | NDCG@10 | MRR | Coverage@10 | Pop. pct@10 |
|---|---|---|---|---|---|
| **RP3β** | **0.461** ± 0.002 | **0.255** ± 0.003 | **0.214** ± 0.003 | 0.60 | 0.93 |
| EASE | 0.456 ± 0.004 | 0.252 ± 0.003 | 0.211 ± 0.003 | 0.60 | 0.92 |
| Hybrid (EASE + content) | 0.456 ± 0.004 | 0.252 ± 0.002 | 0.211 ± 0.003 | 0.59 | 0.92 |
| ItemKNN | 0.452 ± 0.003 | 0.247 ± 0.002 | 0.207 ± 0.003 | 0.48 | 0.93 |
| AssocRules | 0.451 ± 0.003 | 0.246 ± 0.004 | 0.205 ± 0.005 | 0.28 | 0.94 |
| iALS | 0.441 ± 0.003 | 0.242 ± 0.004 | 0.204 ± 0.005 | 0.29 | 0.92 |
| MostPop | 0.429 ± 0.004 | 0.229 ± 0.003 | 0.192 ± 0.004 | 0.18 | 0.95 |
| ContentKNN | 0.135 ± 0.010 | 0.060 ± 0.006 | 0.061 ± 0.004 | 0.99 | 0.55 |
| Random | 0.093 ± 0.006 | 0.043 ± 0.003 | 0.050 ± 0.002 | 1.00 | 0.49 |

![results](../figures/results_ndcg.png)

Paired bootstrap on seed 0 (5,000 resamples of sessions):

| comparison | Δ NDCG@10 | p |
|---|---|---|
| RP3β − EASE | +0.0008 | 0.55 |
| RP3β − MostPop | +0.0241 | < 0.001 |
| AssocRules − MostPop | +0.0183 | < 0.001 |

What I take from this:

- **Popularity is a strong baseline.** It already reaches HR@10 = 0.43, and the best model adds about 3 points. That is typical for small, popularity-skewed basket data, and it's the main reason "beats random" is a meaningless claim on this dataset.
- **The item-item models cluster tightly.** RP3β, EASE, ItemKNN and rules are within 0.01 NDCG of each other, and the top two are indistinguishable. RP3β and EASE get there with about 3× the catalogue coverage of association rules, so they aren't just re-ranking the popular head. Both still recommend mostly popular titles (popularity percentile ≈ 0.92).
- **iALS is the weakest learned model.** It needed heavy regularisation (reg = 30 in 4/5 splits). With only 111 items a low-rank bottleneck has little to compress, and a full item-item matrix is cheap.
- **Metadata doesn't transfer.** ContentKNN is only slightly above random. The tuned hybrid weight was 0, 0.02 or 0.05 in four of five splits, and 0.1 in the fifth. Its test score equals EASE's, and on seed 0 the chosen weight was exactly 0. This follows directly from section 2: genre similarity doesn't explain co-occurrence in this file.

![tradeoff](../figures/accuracy_vs_coverage.png)

**Session length.** With only one input title (length 2), RP3β is clearly ahead (0.255 vs 0.243 for EASE). EASE, iALS and the rules improve steadily as more context arrives. EASE overtakes RP3β from 6–8 titles on, and the rules draw level with it at 9+. RP3β's random walk is effectively a smoothed one-hop co-occurrence score, which helps with little input. EASE's learned item weights can use larger baskets.

![length](../figures/by_session_length.png)

**EASE sensitivity.** Validation NDCG peaks for λ in 250–1000 and is fairly flat around there. The between-split spread is larger than the effect of λ, which is why the selected λ jumps between 250 and 2500 across seeds.

![lambda](../figures/ease_lambda.png)

## 5. Limitations

- The provenance argument in section 2 is circumstantial. The frequency match and the leftover tokens are strong evidence, but I had no access to the person who built the file.
- There are no timestamps or user ids, so this is a set-completion task, not sequential recommendation. Sequence models (GRU4Rec, SASRec) aren't applicable.
- I mapped the grocery-residue tokens to their embedded titles. Treating them as separate items (or dropping them) is equally defensible and would change about 715 interactions.
- Metadata was tagged by me. Genre labels are subjective, and ambiguous titles (Captain America, the unnamed LOTR entry) are guesses.
- 111 items is tiny. Methods that matter at scale (approximate neighbours, sampling-based training) aren't tested here.

## 6. Reproducing

```bash
pip install -r requirements.txt
python scripts/analyze_data.py          # section 1-2 numbers
python scripts/run_experiments.py       # section 4, ~3 min on a laptop CPU
python scripts/make_figures.py
pytest -q
```

## References

- Steck, H. *Embarrassingly Shallow Autoencoders for Sparse Data.* WWW 2019.
- Paudel, B., Christoffel, F., Newell, C., Bernstein, A. *Updatable, Accurate, Diverse, and Scalable Recommendations for Interactive Applications.* ACM TiiS 2017.
- Hu, Y., Koren, Y., Volinsky, C. *Collaborative Filtering for Implicit Feedback Datasets.* ICDM 2008.
- Agrawal, R., Srikant, R. *Fast Algorithms for Mining Association Rules.* VLDB 1994.
- Ferrari Dacrema, M., Cremonesi, P., Jannach, D. *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches.* RecSys 2019. (This is why well-tuned simple baselines are the focus here.)
