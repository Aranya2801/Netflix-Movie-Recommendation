| Model | HR@10 | NDCG@10 | MRR | Coverage@10 | Pop. pct@10 | ILD@10 |
|---|---|---|---|---|---|---|
| RP3beta | 0.461 ± 0.002 | 0.255 ± 0.003 | 0.214 ± 0.003 | 0.60 | 0.93 | 0.75 |
| EASE | 0.456 ± 0.004 | 0.252 ± 0.003 | 0.211 ± 0.003 | 0.60 | 0.92 | 0.76 |
| Hybrid | 0.456 ± 0.004 | 0.252 ± 0.002 | 0.211 ± 0.003 | 0.59 | 0.92 | 0.76 |
| ItemKNN | 0.452 ± 0.003 | 0.247 ± 0.002 | 0.207 ± 0.003 | 0.48 | 0.93 | 0.76 |
| AssocRules | 0.451 ± 0.003 | 0.246 ± 0.004 | 0.205 ± 0.005 | 0.28 | 0.94 | 0.76 |
| iALS | 0.441 ± 0.003 | 0.242 ± 0.004 | 0.204 ± 0.005 | 0.29 | 0.92 | 0.77 |
| MostPop | 0.429 ± 0.004 | 0.229 ± 0.003 | 0.192 ± 0.004 | 0.18 | 0.95 | 0.77 |
| ContentKNN | 0.135 ± 0.010 | 0.060 ± 0.006 | 0.061 ± 0.004 | 0.99 | 0.55 | 0.49 |
| Random | 0.093 ± 0.006 | 0.043 ± 0.003 | 0.050 ± 0.002 | 1.00 | 0.49 | 0.80 |

Seed-0 NDCG@10 with 95% bootstrap CI (resampling sessions):

| Model | NDCG@10 | 95% CI |
|---|---|---|
| RP3beta | 0.2527 | [0.2423, 0.2640] |
| EASE | 0.2520 | [0.2412, 0.2633] |
| Hybrid | 0.2520 | [0.2412, 0.2633] |
| ItemKNN | 0.2489 | [0.2383, 0.2604] |
| AssocRules | 0.2469 | [0.2368, 0.2575] |
| iALS | 0.2461 | [0.2345, 0.2584] |
| MostPop | 0.2286 | [0.2196, 0.2382] |
| ContentKNN | 0.0647 | [0.0576, 0.0718] |
| Random | 0.0400 | [0.0356, 0.0449] |

Paired bootstrap (seed 0, NDCG@10):

| A | B | mean(A-B) | p |
|---|---|---|---|
| RP3beta | EASE | +0.0008 | 0.550 |
| RP3beta | MostPop | +0.0241 | 0.000 |
| AssocRules | MostPop | +0.0183 | 0.000 |
| Hybrid | EASE | +0.0000 | 1.000 |

Chosen hyper-parameters per seed:

- **Random**: {}; {}; {}; {}; {}
- **MostPop**: {}; {}; {}; {}; {}
- **AssocRules**: {"min_support": 20, "max_antecedent": 2}; {"min_support": 10, "max_antecedent": 2}; {"min_support": 10, "max_antecedent": 2}; {"min_support": 20, "max_antecedent": 1}; {"min_support": 20, "max_antecedent": 2}
- **ItemKNN**: {"k": 110, "shrink": 200}; {"k": 110, "shrink": 50}; {"k": 110, "shrink": 200}; {"k": 110, "shrink": 200}; {"k": 110, "shrink": 200}
- **RP3beta**: {"alpha": 0.5, "beta": 0.25, "k": 110}; {"alpha": 1.0, "beta": 0.25, "k": 110}; {"alpha": 1.25, "beta": 0.0, "k": 110}; {"alpha": 1.25, "beta": 0.25, "k": 110}; {"alpha": 1.0, "beta": 0.25, "k": 110}
- **EASE**: {"lam": 2500}; {"lam": 250}; {"lam": 2500}; {"lam": 1000}; {"lam": 250}
- **iALS**: {"factors": 32, "reg": 30.0, "alpha": 0.5}; {"factors": 32, "reg": 30.0, "alpha": 0.5}; {"factors": 8, "reg": 30.0, "alpha": 0.5}; {"factors": 32, "reg": 100.0, "alpha": 10.0}; {"factors": 32, "reg": 30.0, "alpha": 0.5}
- **ContentKNN**: {"k": 110, "other_weight": 1.0}; {"k": 110, "other_weight": 4.0}; {"k": 110, "other_weight": 1.0}; {"k": 110, "other_weight": 1.0}; {"k": 110, "other_weight": 4.0}
- **Hybrid**: {"w": 0.0}; {"w": 0.1}; {"w": 0.02}; {"w": 0.0}; {"w": 0.05}
