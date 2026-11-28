# Netflix Movie Recommendation

[![tests](https://github.com/Aranya2801/Netflix-Movie-Recommendation/actions/workflows/ci.yml/badge.svg)](https://github.com/Aranya2801/Netflix-Movie-Recommendation/actions/workflows/ci.yml)

Session-based recommendation on a small viewing log (7.5k sessions, 111 titles). I compare nine models under one leave-one-out protocol, with tuning on a separate validation split and five random splits. Along the way I found that the dataset is very likely a relabelled grocery-basket dataset, not real viewing data.

The full write-up is in **[docs/report.md](docs/report.md)**.

## Main results

Leave-one-out next-title prediction on held-out sessions, mean ± sd over 5 splits:

| Model | HR@10 | NDCG@10 | Coverage@10 |
|---|---|---|---|
| **RP3β** | **0.461** ± 0.002 | **0.255** ± 0.003 | 0.60 |
| EASE | 0.456 ± 0.004 | 0.252 ± 0.003 | 0.60 |
| Hybrid (EASE + metadata) | 0.456 ± 0.004 | 0.252 ± 0.002 | 0.59 |
| ItemKNN | 0.452 ± 0.003 | 0.247 ± 0.002 | 0.48 |
| Association rules | 0.451 ± 0.003 | 0.246 ± 0.004 | 0.28 |
| iALS | 0.441 ± 0.003 | 0.242 ± 0.004 | 0.29 |
| Most popular | 0.429 ± 0.004 | 0.229 ± 0.003 | 0.18 |
| Content (genre/year/lang) | 0.135 ± 0.010 | 0.060 ± 0.006 | 0.99 |
| Random | 0.093 ± 0.006 | 0.043 ± 0.003 | 1.00 |

- RP3β and EASE are tied (paired bootstrap p = 0.55), and both beat popularity by about 11% NDCG (p < 0.001).
- Popularity alone already gets HR@10 = 0.43, so "better than random" says very little on this data.
- Genre/year/language metadata barely helps, and the tuned hybrid weight ends up at or near 0.

<p align="center"><img src="figures/results_ndcg.png" width="560"></p>

## The data isn't what it looks like

During cleaning I kept running into titles like `whole wheat Star Wars: Episode V …`, `nonfat The Intouchables` and `The Silence of the Lambs bread`. The item frequencies match the public *Market Basket Optimisation* grocery dataset almost one-to-one: The Dark Knight 1,785 vs mineral water 1,788, Pulp Fiction 1,338 vs eggs 1,348, and so on. The co-occurrence structure also doesn't behave like real viewing. Genre overlap barely predicts co-watching (Spearman ρ = 0.06), and LOTR *Fellowship* / *Return of the King* appear together *less* often than chance would predict.

<p align="center"><img src="figures/lift_vs_genre.png" width="560"></p>

That explains why the metadata model fails. It also means a high score here is a statement about basket structure, not about film taste. Details are in section 2 of the report.

## Repo layout

```
data/raw/            original xlsx (unchanged)
data/titles.csv      hand-tagged metadata for the 111 titles
src/netflix_rec/
  data.py            loading, title cleaning, splits
  evaluation.py      leave-one-out protocol, metrics, bootstrap
  models/            Random, MostPop, AssocRules, ItemKNN, RP3beta, EASE, iALS, ContentKNN, Blend
scripts/
  analyze_data.py    cleaning log, dataset stats, provenance checks
  run_experiments.py tuning + test over 5 splits
  make_figures.py
results/             every number in the README/report (csv/json/md)
figures/
app/streamlit_app.py small demo
tests/
```

All models are written from scratch in numpy/scipy (no Surprise or implicit). With 111 items, everything except iALS is a few matrix operations.

## Running it

```bash
pip install -r requirements.txt

python scripts/analyze_data.py
python scripts/run_experiments.py   # ~3 min on CPU, writes results/
python scripts/make_figures.py
pytest -q

streamlit run app/streamlit_app.py
```

or `make all`, or with Docker:

```bash
docker build -t netflix-rec .
docker run -p 8501:8501 netflix-rec
```

<p align="center"><img src="figures/app_screenshot.png" width="720"></p>

The demo lets you pick titles, choose a model and see the top-N, along with which of your titles contributed most to each recommendation.

## Notes / things I'd do next

- Re-run the comparison on a real implicit-feedback dataset (MovieLens-1M as binary sessions) to check whether the ranking of models holds and whether metadata helps there.
- Test treating the grocery-residue tokens as separate items instead of merging them (affects about 715 interactions).
- Add SLIM and a session-kNN baseline.

## License

MIT
