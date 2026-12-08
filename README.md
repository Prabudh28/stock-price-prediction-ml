# Stock Price Direction Prediction with Tree Ensembles

MSc FinTech coursework (AI and Machine Learning in Financial Services, 7FNCE043W, University of Westminster, 2025). Can Extra Trees and Random Forest classifiers predict whether Reliance Industries (RELIANCE.NS) will close higher tomorrow, and would trading on those signals beat buy-and-hold?

## Approach

- **Data:** daily OHLCV for RELIANCE.NS, January 2014 – December 2024, from Yahoo Finance via `yfinance` (2,710 trading days).
- **Features:** daily return, 20- and 50-day rolling mean and standard deviation, and 1- and 2-day lagged returns.
- **Target:** 1 if the next day's close is higher, otherwise 0.
- **Split:** chronological 70/30 with no shuffling (1,862 training days, 799 test days from October 2021), so the model never sees the future.
- **Models:** `ExtraTreesClassifier` and `RandomForestClassifier` (100 trees each), with 5-fold cross-validation on the training set.
- **Backtest:** hold the stock on days the model predicts a rise, otherwise stay in cash.

## Results (test set, Oct 2021 – Dec 2024)

| Model | CV accuracy | Test accuracy | ROC AUC | Growth of 1 unit |
|---|---|---|---|---|
| Buy and hold | – | – | – | 1.04 |
| Extra Trees | 47.3% | 50.1% | 0.52 | **1.31** |
| Random Forest | 45.9% | 52.6% | 0.52 | 1.15 |

![Cumulative returns: market vs model strategies](figures/cumulative-returns.png)

## What this shows

- **Direction is close to unpredictable from price features alone.** Accuracy and AUC sit only just above chance, which is consistent with weak-form market efficiency.
- **The backtest edge is thin.** Extra Trees predicts "up" on 94% of test days, so its strategy is mostly buy-and-hold that sits out a few days. Its outperformance comes from a small number of avoided down days, and it ignores transaction costs and slippage.
- **Next steps:** walk-forward validation, costs in the backtest, and non-price features (volume, market index, sentiment).

| ROC curves | Feature importance |
|---|---|
| ![ROC curves](figures/roc-curves.png) | ![Feature importance](figures/feature-importance.png) |

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook stock_direction_prediction.ipynb
```

The notebook downloads its data from Yahoo Finance, so no data files are needed.

## Files

| Path | Contents |
|---|---|
| `stock_direction_prediction.ipynb` | Data collection, features, models, evaluation and backtest |
| `report.pdf` | Coursework report |
| `figures/` | Key charts exported from the notebook |
