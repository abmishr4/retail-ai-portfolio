# Fulfillment Forecasting

Forecasts units shipped per day at chain, region and store level, for staffing and transport planning.

This is a public, simplified rebuild of a multi-level shipment forecasting engine I built for production. The code is new, and the retailer and its data are synthetic. Run the demand pipeline first, then `python tools/run_pipelines.py fulfillment_forecast` and `python -m pytest products/fulfillment-forecasting`. Include both product roots on PYTHONPATH. Open /fulfillment-forecast/.

At the synthetic retailer, all 58 active stores need more packing time at their recent pace. At 30 units per hour the increase is **44.4 hours over 7 days** and **126.6 hours over 28 days**. Neither period has a store with spare hours.

`GET /api/fulfillment-forecast/staffing?units_per_hour=30` divides each store's reconciled units by throughput. Compare with the same number of days at that store's mean daily fulfilled units over the last 28 calendar days, including zero days, at the same rate. Sum positive differences before rounding. Negative differences identify possible help within a region. Region is a proxy for proximity. Actual schedules, travel, breaks and task mix are unknown.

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

The initial stack lost at chain level (9.89%). That motivated adding the seasonal input, so these are development results. Individual stores remain noisy. All 58 active stores were mature. Tests exercise the age boundary separately.

The production system ran weekly managed and custom model comparisons, matched categories across sources and persisted attributions. This demo uses aligned synthetic keys and a single forecast vintage.

