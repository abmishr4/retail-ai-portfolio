# SPEC: fulfillment-forecasting (package `fulfillment_forecast`, slug `fulfillment-forecast`)

## What the production system did (generic)
A multi-level forecasting engine for e-commerce fulfillment shipment volume, used for labor and transportation planning, at three levels: **chain**, **region/district** and **individual fulfilling stores**. Several pipelines ran weekly: AutoML leaderboards and custom stacked ensembles (tree models plus a Ridge meta-learner on out-of-fold predictions), with fuzzy matching to align categories across sources and feature attribution written back. Store-level models only covered stores with at least 12 months of history (**maturity gating**); newer stores got a scaled regional profile. The daily sales forecast (actuals to yesterday, then forecast) was an input feature.

## Build
1. `pipeline.py:run()`. Depends on `artifacts/demand-forecast/forecast_total_daily.parquet` (if it is missing, fall back to a seasonal-naive sales forecast and log it).
   - Target: daily shipped units by ship date from `fact_shipment_lines` (`fulfilled_units`), by level: chain total; region (store ship nodes by `dim_store.region`, DCs by zone); store (store nodes only).
   - Features: calendar, events, sales forecast/actual (the demand forecast feature), lags (7, 14, 28, 364), rolling means, store age.
   - Models: seasonal-naive baseline; XGBoost; random forest; Ridge-stacked ensemble on time-series out-of-fold predictions. Chain and region: one model per series. Store: one **pooled** model over mature stores with store id/size/region features.
   - Maturity gating: stores open < 365 days at the cutoff get forecast = region store-average profile × size factor × ramp; flag `method = "gated_profile"`.
   - Reconciliation: store forecasts scaled so their sum matches the region-level store-node forecast (top-down proportional); document it.
   - Backtest last 56 days: WAPE per level for baseline vs ensemble.
   - Forecast 56 days ahead. Outputs `artifacts/fulfillment-forecast/`: `forecast.parquet` (date, level, series_id, method, forecast, lower, upper), `backtest.parquet`, `leaderboard.json`, `metrics.json`.
2. `api.py`: `GET /levels`, `GET /series?level=`, `GET /forecast?level=&series_id=`, `GET /leaderboard`, `GET /stores` (with maturity status).
3. `static/index.html`: level tabs (chain / region / store) → series picker → actual vs forecast chart with band; a store map-like grid (cards by region) colored by forecast change; leaderboard; a gated-stores list explaining why they use a profile.

## Evaluation (tests)
- Ensemble WAPE beats baseline at chain and region level; report store-level too.
- Gated stores are exactly those open < 365 days at the cutoff.
- Reconciled store sums equal the region store-node forecast (±0.1%).
- Runs in under 3 minutes.
