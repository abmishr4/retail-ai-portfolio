# Demand Forecasting

Forecasts daily sales for each merchandise division, then splits them down to classes to flag peak weeks and thin supply.

This is a public, simplified rebuild of a family of sales forecasting models I built for production. The code is new, and the retailer and its data are synthetic. From the repository root run `python tools/run_pipelines.py demand_forecast`, then `python -m pytest products/demand-forecasting`. Open /demand-forecast/ in the hub.

![Division sales forecast with backtest](docs/division-forecast.png)

```mermaid
flowchart LR
  Orders --> Features
  Calendar --> Features
  Promotions --> Features
  Features --> Trees --> Ridge --> Daily
  Seasonal --> Ridge
  Daily --> Fulfillment
  Daily --> Classes
  Inventory --> Classes
  Plan --> Classes
```

## Design

Each division trains XGBoost and random forest on daily sales with four lags, trailing averages, trend and calendar signals. We assume dated non-weather events and promotions are scheduled in advance. Missing schedules give zero flags. Class discounts receive equal class weights. Five expanding folds generate one-step predictions for nonnegative Ridge alongside sales 364 days ago scaled by trailing 56-day growth. The outer evaluation freezes growth and feeds only predicted sales into subsequent lags. The final refit projects 120 days. Bands use the holdout absolute error 90th percentile and have no coverage guarantee.

Weekly class weights combine eight-week sales share with LY target-week sales relative to the preceding eight-week reference at the LY cutoff. Normalization preserves division totals. Recent AUR converts revenue to units for supply. The chain file keeps holdout forecasts separate from realized sales.

## Evaluation

WAPE over 56 days ending 2026-11-28, absolute error divided by actual sales. The first two-tree stack won twice. Adding the seasonal input after inspecting this result makes this a development backtest. An independent future window is needed. The published forecast uses the stack consistently even where another learner wins.

**The stack beats the seasonal baseline in all four divisions, but XGBoost alone beats the stack in all four.** On this data the extra layer does not pay for itself.

|Division|Seasonal|Boost|Forest|Stack|
|---|---:|---:|---:|---:|
|Apparel|11.77%|10.43%|10.15%|10.74%|
|Footwear|13.19%|10.18%|10.91%|12.15%|
|Home & Kitchen|11.16%|9.44%|9.65%|10.43%|
|Outdoor & Garden|17.04%|11.19%|12.73%|13.07%|

The production version also compared managed models and neural networks, selected division winners, retained forecast vintages and sent notifications. This demo overwrites a single run.

