# Freight Rate Prediction

Predicts `posted_rate` for Nov-Dec 2025 truck loads from Jan-Oct 2025 data.

## Setup

1. Put Spotter's files in `data/`: `train_test.csv`, `validation.csv`,
   `validation_predictions_template.csv`, `december_chart_inputs.csv`
2. Install the requirements:

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python src/predict.py    # creates validation_predictions.csv and december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

The second command checks both files and creates `scorer_results/candidate_december.png`.

To see how the model was chosen:

```bash
python src/baseline.py        # distance + equipment baseline on three time-based folds
python src/evaluate.py        # main model on the same folds
python src/leakage_check.py   # why quote_signal is not used
```

## Approach

- **Time-based split:** always train on earlier months and test on later ones, because the task is to predict future loads.
- **`quote_signal` is dropped:** its link to rate per mile flips between about +0.99 and -0.99 from month to month, and it looks like noise in Nov-Dec.
- **Data fixes:** negative weights are treated as sign errors, missing weights use the median, and missing `market_index` uses that day's median.
- **Bad rates:** 677 loads with rates far from normal are removed from training only.
- **Quarter-end:** rates climb over about the last 30 days of each quarter, so the model has a feature for it.
- **Model:** a linear part (market, trend, quarter-end), then boosted trees, then a small lane correction.

## Results (MAPE)

| Test period | Baseline | Main model | Main model, bad rates included |
|---|---|---|---|
| May-Jun | 6.02% | 1.46% | 3.74% |
| Jul-Aug | 3.60% | 1.42% | 3.72% |
| Sep-Oct | 3.46% | 1.53% | 4.05% |

The first two columns leave out bad rates in the test period.

## Limitations

- The quarter-end pattern was found using all ten months, so these scores may be slightly optimistic.
- Nov-Dec predictions assume the Jan-Oct trend continues.

![December predictions](scorer_results/candidate_december.png)
