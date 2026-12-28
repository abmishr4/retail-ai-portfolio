# SPEC: retail-analytics-sql (package `analytics_sql`, slug `analytics`)

## What the production systems did (generic)
A suite of scheduled SQL reports, run early each morning, writing reporting tables behind executive and operations dashboards:
1. **Top-line scorecard:** daily omnichannel scorecard: online demand, orders, units, traffic, conversion; store, online and enterprise sales; gross margin; department demand by order source. Each metric for yesterday, WTD, MTD, QTD and YTD, **this year vs last year** matched through the fiscal calendar's LY date.
2. **Online assortment gap / missed sales:** compared store assortment with the e-commerce catalog at SKU level every day; for SKUs stocked and selling in stores but not online it **estimated missed online sales** (store sales × the class's online-to-store ratio), and published gap worklists with a priority ranking and summary tables. Drop-ship and clearance items were treated separately.
3. **Short-pick report:** for store-fulfilled online orders, allocated vs fulfilled vs short-picked units by day × store × item for the last 8 fiscal weeks with LY comparison, plus a store summary ranking stores by short-pick rate and inventory-driven short picks.
4. **Fulfillment allocation report:** allocated and fulfilled units by fiscal week, merchandise hierarchy, ship status, fulfillment type and ship node, for the last 14 fiscal weeks.

## Build
1. `sql/*.sql`: one file per report, DuckDB SQL in a BigQuery-compatible style (CTEs, window functions, no vendor-specific magic). Parameterize the as-of date as `$as_of` (bind it from Python). Write clear headers explaining grain, filters and definitions.
2. `pipeline.py:run()`: executes each SQL into `artifacts/analytics/<report>.parquet`, plus `metrics.json` (row counts, run time, data checks: TY/LY coverage, no negative units, reconciliation: scorecard enterprise sales = SUM(fact_order_lines.sales) for the same dates).
3. `api.py`: `GET /reports` (catalog with descriptions), `GET /scorecard`, `GET /assortment-gaps?limit=` (+ summary by class), `GET /short-picks` (store summary + top items), `GET /allocation?weeks=`, `GET /sql/{report}` (returns the SQL text for display).
4. `static/index.html`: tabs per report. Scorecard = KPI tiles (TY, LY, delta) for each period + trend chart. Gaps = summary by class + prioritized worklist. Short picks = store ranking bar chart + drill-down table. Allocation = stacked bars by fulfillment type. Each tab has "View SQL" (a syntax-highlighted panel) so reviewers can read the query.

## Evaluation (tests; ground truth)
- Assortment gaps: among planted `online_assortment_gaps.style_ids` with store sales in the last 90 days, recall **≥ 95%**; precision **≥ 90%** (flagged styles that are planted gaps).
- Short picks: at least **4 of the 5** planted hot-spot stores are in the top 5 by short-pick rate.
- Scorecard reconciliation exact to the cent; LY dates come from `dim_calendar.date_ly`.

## M1A: assortment history prototype (isolated, not integrated)
- `analytics_sql/assortment/` rebuilds up to 24 months of synthetic daily SKU inventory, catalog availability, onboarding stages and publication events around the frozen tables. Entry point: `simulation.generate(AssortmentConfig(...))`. It returns data in memory and writes nothing.
- The report, pipeline, API and page don't use it. It is a synthetic reconstruction, not observed history, and must not be used to measure forecast accuracy.
- Contracts, limits, scenario coverage and open decisions: `ASSORTMENT_DESIGN.md`. Tests: `tests/test_assortment_simulation.py`.
