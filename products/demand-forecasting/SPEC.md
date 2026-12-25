# SPEC: demand-forecasting (package `demand_forecast`, slug `demand-forecast`)

## What the production system did (generic)
A family of daily sales forecasting models per merchandise division, about a year ahead. Two styles were run side by side: managed **AutoML** baselines and **custom Python ensembles** (tuned gradient boosting models, random forest and an MLP stacked under a linear meta-learner trained on out-of-fold predictions). Features: calendar (fiscal week, day of week, holidays, events), lags and rolling statistics, promotions, YoY. Each run wrote forecasts, evaluation metrics and feature attributions, kept forecast history per run date, and posted a notification. A leaderboard picked the best model per division.
A downstream weekly report **split the division forecast down to merchandise classes** (using recent class share with seasonality), flagged peak classes for the next 4 fiscal weeks, computed weeks of supply from inventory, and compared class forecasts with the financial plan and last year.

## Build
1. `pipeline.py:run()`
   - Target: daily total sales (store + online) per division, from fiscal 2023 to the as-of date.
   - Features (`features.py`): fiscal week, day of week, day of year (sin/cos), holiday/event flags from `external_events.json`, promo intensity per division per day from `dim_promotion`, lags (7, 14, 28, 364), rolling means, trend. For future dates use only known-in-advance features (calendar, planned promos, events) plus a recursive strategy or direct multi-horizon; document which.
   - Models (`models.py`): seasonal-naive baseline (same day LY × trailing YoY growth); gradient boosting (XGBoost); random forest; Ridge meta-learner on 5-fold **time-series** out-of-fold predictions = stacked ensemble.
   - Backtest: train up to as-of − 56 days, forecast the next 56; WAPE, MAPE and bias per model and division into a leaderboard. Feature importance for the boosted model.
   - Final forecast: refit on everything, forecast as-of + 1 → end of the next fiscal year (or at least 120 days).
   - Class split (`class_split.py`, the downstream report): class share of division = last 8 weeks' share × class seasonal index from LY; next 4 fiscal weeks per class: forecast, LY actual, plan (`fact_plan`), weeks of supply = chain on-hand (`fact_inventory_weekly`, latest) / forecast weekly units (via AUR); peak flag when forecast > 1.25 × trailing 8-week average.
   - Outputs in `artifacts/demand-forecast/`: `forecast_daily.parquet` (date, division, model, forecast, lower, upper), `backtest.parquet`, `leaderboard.json`, `feature_importance.json`, `class_next4wk.parquet`, `metrics.json`.
2. `api.py`: `GET /divisions`, `GET /forecast/{division}` (actuals for the last 365 days + forecast + interval), `GET /leaderboard`, `GET /backtest/{division}`, `GET /class-outlook` (next-4-week table), `GET /importance`.
3. `static/index.html`: division selector; actual vs forecast chart with interval band and backtest overlay; leaderboard table (baseline vs ensemble); feature importance bars; class-outlook table with peak and weeks-of-supply badges and vs-plan/vs-LY deltas.

## Evaluation (tests)
- The stacked ensemble's backtest WAPE **beats the seasonal-naive baseline** in at least 3 of 4 divisions; report all numbers.
- No leakage: a test confirms features for date d use only data before d (for lag features).
- Class split sums back to the division forecast within 0.5%.
- Full pipeline runs in under 3 minutes.

## Note for fulfillment-forecasting
Also write `artifacts/demand-forecast/forecast_total_daily.parquet` (date, forecast_sales, actual_sales where known) for the chain total; the fulfillment model uses it as a feature.
