# Quant Alpha Engine

**Can a model identify which price barrier will be reached first?** This standalone research version of IndianMarketScanner reconstructs the classifier from daily bars, so the entire experiment runs without a broker account or database.

## Why the split matters

In a panel of 500 stocks, skipping ten rows might skip only part of one trading day. A training example that uses the next ten sessions to determine its label could still see prices in the test period.

[The splitter](engine.py) partitions **unique dates** into five expanding windows. For each symbol it records the date of the tenth future observation, even if the price hits a barrier early. A training example is eligible only when that date precedes the first test date. This also handles missed sessions and sparse symbols.

```text
          observations       label horizon     │ evaluation
A         ●──────────────────► ✓               │
B                  ●───────────────────────────┼──► excluded
                                               │ first test day
```

## Reproduce the experiment

Use Python 3.13 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python engine.py
```

The default run generates eight seeded random walks across 800 weekdays. [Full example output](example.json) includes train and test counts, dates and both metrics per fold.

| Fold | Last training horizon | First test date | XGBoost macro F1 | Majority macro F1 |
|---|---|---|---:|---:|
| 1 | 2022-02-24 | 2022-02-25 | .3120 | .2326 |
| 2 | 2022-07-12 | 2022-07-13 | .3448 | .2431 |
| 3 | 2022-11-25 | 2022-11-28 | .2854 | .2532 |
| 4 | 2023-04-12 | 2023-04-13 | .3327 | .2571 |
| 5 | 2023-08-28 | 2023-08-29 | .2910 | .2379 |

The majority baseline wins on accuracy in four folds. XGBoost scores higher on macro F1 in all five because that metric weights each class equally. These synthetic results illustrate class imbalance and provide no evidence of market profitability.

## Try daily bars

Run `python engine.py --csv bars.csv`. Provide one row per symbol and UTC day with columns `symbol,date,close,high,low,volume`. Use consistently adjusted prices and ISO dates. Allow 200 observations for EMA warmup and ten more for labeling, plus at least 60 usable dates. Each training window needs all three classes.

1. Compute 13 price, momentum, volatility and volume features separately for each symbol using only data available at the close.
2. From that close, set an upper barrier two average true ranges away and a lower barrier one range away. Record the first touch over the next ten observations. The third outcome is expiration. Drop unresolved same-bar ties and incomplete horizons.
3. Fit a fresh XGBoost classifier per fold and compare it with the most frequent training class. The tests cover both barrier orders, ties, expiry, missing sessions, duplicate rows, feature causality and horizon overlap.

## Scope

The source application also handles market ingestion, scoring and execution. This version isolates model evaluation. Removing ambiguous bars changes the evaluation population. Overlapping events within test windows are correlated. Real research would also need point-in-time constituents, transaction costs, a separate final holdout and a sensitivity analysis of the barrier assumptions.
