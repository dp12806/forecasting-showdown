# Forecasting Showdown: do AI foundation models beat classical forecasting?

On 1,500 Walmart products, the zero-shot foundation model **TimesFM had the lowest error in every
segment and every test window**, but on products that rarely sell it "wins" mostly by forecasting
almost zero. Its demand is about 78% too low there. A low error score is not the same as a useful forecast.

## Results

WMAPE (lower is better) over 3 walk-forward windows × 28 days. From `results/leaderboard.csv`.

| Model | All (1500) | Smooth (447) | Intermittent (1050) | Seconds / window |
|---|---|---|---|---|
| SeasonalNaive | 1.024 | 0.876 | 1.363 | 25.8 |
| AutoETS | 0.863 | 0.700 | 1.233 | 99.5 |
| CrostonOptimized | 0.906 | 0.731 | 1.307 | 18.1 |
| TSB | 0.892 | 0.735 | 1.250 | 35.9 |
| LightGBM (global, Tweedie) | 0.889 | 0.696 | 1.327 | 10.0 |
| Chronos-Bolt (zero-shot) | 0.776 | 0.679 | 0.995 | 44.1 |
| **TimesFM 2.5 (zero-shot)** | **0.762** | **0.666** | **0.979** | 337.1 |

The 3 short-history products are left out of the table: 3 products are too few for a claim.
Run times are from `results/runtimes.json` (laptop CPU).

![WMAPE by segment](results/wmape_by_segment.png)
![Accuracy vs cost](results/accuracy_vs_cost.png)

### Is the win real? (`results/reliability_gaps.csv`, `results/reliability_windows.csv`)

95% bootstrap intervals over products (1000 resamples):

| Segment | Comparison | WMAPE gap | 95% interval |
|---|---|---|---|
| All | TimesFM − AutoETS | −0.101 | −0.111 to −0.091 |
| Smooth | TimesFM − AutoETS | −0.034 | −0.042 to −0.026 |
| Smooth | TimesFM − LightGBM | −0.030 | −0.036 to −0.024 |
| Smooth | TimesFM − Chronos | −0.013 | −0.016 to −0.010 |
| Smooth | LightGBM − AutoETS | −0.003 | −0.008 to 0.002 (a tie) |

TimesFM is the best model in all 3 windows, in every segment.

### The intermittent trap (the most important finding)

A forecast of **zero every day** scores WMAPE = 1.000. On intermittent products (more than half of
the days have zero sales), TimesFM scores 0.979: only a little better than "always zero". AutoETS,
Croston and TSB score worse than "always zero". Bias shows what is going on:

| Model | Intermittent bias |
|---|---|
| TimesFM | −0.782 |
| Chronos | −0.799 |
| AutoETS | −0.053 |

The foundation models predict close to the median, and the median of an intermittent product is 0.
WMAPE rewards that. A store that used these forecasts would run out of stock. Even on smooth
products, TimesFM's bias is −0.185 (AutoETS +0.015, LightGBM −0.002).

### Hierarchy (`results/by_level.csv`, `results/reconciliation_effect.png`)

Product forecasts were reconciled so that they add up to department, category and store totals.
MinTrace (OLS) removes most of TimesFM's bias at product level (−0.367 → +0.001), but WMAPE rises from
0.762 to 0.893. There is a trade: less bias, more error per product.

![Reconciliation effect](results/reconciliation_effect.png)

### Can a small LLM agent pick the model? (`results/agent_vs_baselines.csv`)

A local LLM (qwen2.5:3b via Ollama) read the leaderboard and run times through tools and picked
one model per segment. It did worse than "always use TimesFM" in every segment. For example, on
intermittent products it picked SeasonalNaive (1.363) and not TimesFM (0.979).

## Question

Foundation models are big, slow and new. Classical models are small, fast and well understood.
Retail demand has many products that sell only on some days. Does the new kind of model actually
forecast those products better, and does the usual error metric show the real answer?

## Approach

- **Data:** M5 (Walmart), store CA_1, categories HOBBIES and HOUSEHOLD, 1,500 products, the last
  730 days. Hierarchy: Total → Category → Department → Product.
- **Segments:** smooth / intermittent (more than 50% zero days) / short history (first sale in the
  last 180 days).
- **Evaluation:** 3 walk-forward windows × 28-day horizon. Metrics: WMAPE and bias.
- **Models:** SeasonalNaive, AutoETS, CrostonOptimized, TSB (statsforecast); LightGBM global model
  with a Tweedie loss (mlforecast); Chronos-Bolt and TimesFM 2.5 zero-shot.
- **Reconciliation:** BottomUp and MinTrace (OLS) for every model. MinTrace (mint_shrink) only for the
  statsforecast models, because it needs in-sample fitted values (LightGBM and the foundation
  models have none).
- **Reliability:** WMAPE per window and bootstrap intervals over products (`reliability.py`).
- **Tests** (`tests/test_pipeline.py`): no data leakage between windows; WMAPE and bias match a
  hand-computed example; reconciled product forecasts add up to the total; the pipeline writes the
  leaderboard.

## What didn't work

- **WMAPE alone is misleading** on intermittent demand (see the trap above). I report bias next to
  every WMAPE number.
- **The LLM agent** never beat the simplest rule ("always use the best single model"). An early
  version also hid its failures: when it gave no answer, the code silently filled in the best model.
  It now writes `NO_PICK`.
- **Run-time bug:** at first the 4 statsforecast models were fitted in one call and the time was split
  equally. Each model now has its own timer.
- **mint_shrink** cannot run for LightGBM, Chronos or TimesFM (no in-sample fits).
- **Short history** has only 3 products, so I make no claims about it.

## How to run

```bash
pip install -r requirements.txt
python -m tests.test_pipeline        # quick checks on small fake data (< 1 minute)
python run_all.py --synthetic        # test on fake data first
# download M5 from Kaggle → put sales_train_evaluation.csv and calendar.csv in data/raw/
python run_all.py                    # classical + LightGBM
python run_all.py --foundation       # + Chronos/TimesFM (Colab GPU recommended)
python run_all.py --agent-only       # LLM selector on the saved results (needs Ollama + qwen2.5:3b)
python reliability.py                # per-window WMAPE and bootstrap intervals
```

Foundation models on a free GPU: open `notebooks/colab_foundation_models.ipynb` in Google Colab
(T4 GPU). It clones the project, downloads M5 with your own `kaggle.json`, installs
`chronos-forecasting` and `timesfm[torch]`, runs `python run_all.py --foundation` and zips
`results/` for download. Never commit `kaggle.json`.

## Next steps

- A metric that does not reward zero forecasts on intermittent products (for example a scaled error
  or a service-level / stock-out view).
- Price and event features for LightGBM.
- A larger model for the selector agent, or replace it with a rule-based selector.

## Tech stack

Python · pandas · statsforecast · mlforecast / LightGBM · Chronos-Bolt · TimesFM 2.5 · hierarchicalforecast (MinTrace) · Ollama (qwen2.5:3b) · Google Colab (T4 GPU)

## Project structure

```
forecasting-showdown/
├── src/                  data loading, hierarchy, splits, classical / ML / foundation models, LLM selector agent
├── eval/                 WMAPE and bias metrics
├── tests/                leakage, metric and reconciliation checks
├── notebooks/            Colab notebook for the GPU models
├── results/              leaderboard, segment and level tables, charts, reliability intervals
├── reliability.py        per-window WMAPE and bootstrap intervals
├── run_all.py            one entry point for the whole pipeline
└── config.yaml
```

## Data and licence notes

- The M5 data comes from the Kaggle "M5 Forecasting - Accuracy" competition. It is **not redistributed here**: accept the competition rules and download it yourself (see How to run).
- Large intermediate files (`forecasts.parquet`) are not committed. Re-create them with `python run_all.py`.

## Author

**Drashti Padhiyar** · B.E. Computer Science Engineering, LJ University · [LinkedIn](https://linkedin.com/in/drashti-padhiyar) · [GitHub](https://github.com/dp12806)

Released under the [MIT License](LICENSE).
