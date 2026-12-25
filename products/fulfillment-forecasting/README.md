# Fulfillment Forecasting

Forecasts units shipped per day at chain, region and store level, for staffing and transport planning.

![Packing hours for the next 28 days](docs/chain-forecast.png)

This is a public, simplified rebuild of a multi-level shipment forecasting engine I built for production. The code is new, and the retailer and its data are synthetic. Run the demand pipeline first, then `python tools/run_pipelines.py fulfillment_forecast` and `python -m pytest products/fulfillment-forecasting`. Include both product roots on PYTHONPATH. Open /fulfillment-forecast/.

Stores at the synthetic retailer face **48.0% more packing work next week**. At 30 units per hour the forecast is 136.9 hours against a usual 92.5. The next 28 days peak on Monday, November 30, 2026 at 27.0 hours. All 58 stores exceed their usual pace over both planning periods, so the page hides the spare hours section.

`GET /api/fulfillment-forecast/staffing?units_per_hour=30` divides each store's reconciled units by throughput. Compare with the same number of days at that store's mean daily fulfilled units over the last 28 calendar days, including zero days, at the same rate. The headline divides total next-week hours by seven days at the combined trailing pace and subtracts one. The chart shows daily store totals against that daily pace. The ranking shows six stores first by extra hours for the selected period. The API also retains the sum of positive differences before rounding. Negative differences identify possible help within a region. Region is a proxy for proximity. Actual schedules, travel, breaks and task mix are unknown.

```mermaid
flowchart LR
  SalesVintage --> Features
  Shipments --> Features
  Features --> AggregateModels
  Features --> PooledStores
  StoreAge --> Profile
  Profile --> Reconciliation
  PooledStores --> Reconciliation
  AggregateModels --> Reconciliation
  Reconciliation --> Staffing --> Dashboard
  Shipments --> Staffing
```

## Forecast design

Use historical sales through each origin and the corresponding demand vintage thereafter. Missing forecasts trigger a logged 364-day fallback. Only scheduled calendar events enter the models. Seven-day recursive blocks use lags and means ending at least seven days back. Each chain, store region, DC zone and vendor series gets separate trees and a five-fold expanding Ridge stack with a seasonal input. The vendor bucket preserves chain coverage. Chain forecasts remain independent.

A pooled tree stack learns from every fifth mature store-day on a rotating schedule for runtime. Stores younger than 365 days take the mature regional mean times a size weight and a linear ramp from 40% to 100% over a year. Daily shares of raw store estimates allocate each store-region forecast exactly, with equal shares for zero totals. Bands use each series' 90th percentile absolute backtest error. They are descriptive and do not reconcile.

## Evaluation

56 days through 2026-11-28. WAPE pools absolute errors over units at each level.

|Level|Seasonal|Stack|
|---|---:|---:|
|Chain|7.96%|6.89%|
|Region|13.87%|12.18%|
|Store|66.19%|49.46%|

The initial stack lost at chain level (9.89%). That motivated adding the seasonal input, so these are development results. Summing stores by day before computing error gives 9.27% versus 49.46% for individual stores. This excludes distribution centers and vendors. Treat the ranking as a starting point for checking schedules. All 58 active stores were mature. Tests exercise the age boundary separately.

The production system ran weekly managed and custom model comparisons, matched categories across sources and persisted attributions. This demo uses aligned synthetic keys and a single forecast vintage.

