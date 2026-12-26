# Demand Forecasting

Forecasts daily sales for each merchandise division, then splits them down to classes to flag peak weeks and thin supply.

![Categories that run out first](docs/division-forecast.png)

This is a public, simplified rebuild of a family of sales forecasting models I built for production. The code is new, and the retailer and its data are synthetic. From the repository root run `python tools/run_pipelines.py demand_forecast`, then `python -m pytest products/demand-forecasting`. Open /demand-forecast/ in the hub.

At the synthetic retailer, **$301,100 in forecast sales are at risk** if no deliveries arrive over eight weeks. Six of 46 categories exhaust stock. Wall Decor has 3.6 weeks of supply and runs out first, in the week ending December 26, 2026. Womens Boots has 4,937 units in the snapshot and stays covered.

```mermaid
flowchart LR
  Orders --> Features
  Calendar --> Features
  Promotions --> Features
  Features --> Trees --> Ridge --> Selection --> Daily
  Trees --> Selection
  Seasonal --> Selection
  Seasonal --> Ridge
  Daily --> Fulfillment
  Daily --> Classes
  Inventory --> Classes --> Reorder
  Plan --> Classes
```

## Design

Each division trains XGBoost and random forest on daily sales with four lags, trailing averages, trend and calendar signals. We assume dated non-weather events and promotions are scheduled in advance. Missing schedules give zero flags. Class discounts receive equal class weights. Five expanding folds generate one-step predictions for nonnegative Ridge alongside sales 364 days ago scaled by trailing 56-day growth. The outer evaluation freezes growth and feeds only predicted sales into subsequent lags. The final refit projects 120 days. Bands use the holdout absolute error 90th percentile and have no coverage guarantee.

Weekly class weights combine eight-week sales share with LY target-week sales relative to the preceding eight-week reference at the LY cutoff. Normalization preserves division totals. Recent AUR converts revenue to units for supply. The chain file keeps holdout forecasts separate from realized sales.

## Evaluation

For each division, three expanding fits predict consecutive 56-day windows ending 168, 112 and 56 days before the as-of date. Lowest pooled absolute error divided by pooled actual sales (WAPE) wins. All candidates share recursive lag inputs from the stack. The selected column supplies the published daily forecast, band calibration and chain backtest vintage.

The latest 56 days through 2026-11-28 are excluded from selection. Earlier development of the stack used this period to decide to include a seasonal input. It remains a development benchmark. Latest WAPE follows the selection score below. The published model beat the seasonal baseline in all four divisions. Only Footwear retained the lowest error.

|Division|Published|Earlier WAPE|Seasonal|Boost|Forest|Stack|
|---|---|---:|---:|---:|---:|---:|
|Apparel|Boost|9.38%|11.77%|10.43%|10.15%|10.74%|
|Footwear|Boost|9.50%|13.19%|10.18%|10.91%|12.15%|
|Home & Kitchen|Forest|8.85%|11.16%|9.44%|9.65%|10.43%|
|Outdoor & Garden|Forest|10.89%|17.04%|11.19%|12.73%|13.07%|

## Discount simulator

Pick a category, start date, length and discount. The simulator starts from the forecast above, adds the extra units past discounts brought, and marks two points on the margin curve: the discount that earns the **most margin**, and **break-even**, the deepest one that still earns at least the full-price margin. Units are capped at the stock expected on the start date. Jackets for the first week of December earns the most at 7% off and breaks even at 14%.

- **Demand response.** Each past single-category promotion is compared with that category's usual share of units in the three weeks either side. Extra units grow in a straight line with the discount, which matches the averages at the four depths tried. A category's own rate is pulled toward the average when it has few promotions. The page plots those promotions against the estimate.
- **Test.** Fitted on earlier years, then asked to predict units sold in the latest year's 129 promotions, it missed by **6.9%**. Ignoring the discount missed by 26.0%. A separate test checks the lift against the rate planted in the synthetic data.
- **Uncertainty.** Each category has 3 to 19 promotions, so past promotions are resampled 300 times and the middle 80% of break-even points is shown. It is often wide: 0% to 23% for Jackets.
- **Limits.** Past promotions ran from 15% to 30%, so a best discount below 15% is an idea to test in a few stores. Sales taken from other categories or later weeks aren't counted, and unit cost is assumed not to change.

## Reorder assumptions

`GET /api/demand-forecast/reorder` uses eight weeks from `class_weekly.parquet`. The original four-week extract remains available. Sum current snapshot units across SKUs and locations by class. Divide weekly forecast sales by the class's trailing 56-day sales per unit, then remove the share of units fulfilled as DROP_SHIP over those same days. All three vendor-supported classes retain demand. The API lists any class below one projected in-house unit over eight weeks in `excluded`. None qualify here.

Accumulate adjusted units until stock runs out, assuming uniform demand within each week. Value excess units at the same average price. Beyond eight weeks, rank by coverage at average demand without extending the risk window. When stock covers the horizon the page leads with coverage. The API refreshes stock on older extracts too. Its `weekly_risk` sensitivity substitutes the latest weekly class inventory and puts **$302,233** at risk for the synthetic retailer. Similar totals mask different priorities. Weekly inventory shows no exposure for Wall Decor. Stock is pooled across locations and variants. No incoming orders are known. Substitution and local shortages could change exposure.

The production version also compared managed models and neural networks, selected division winners, retained forecast vintages and sent notifications. This demo overwrites a single run.

