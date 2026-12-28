# Retail Analytics Reports

Four SQL reports: a fiscal scorecard, items missing from the online store, short picks, and fulfillment allocation.

This is a public, simplified rebuild of scheduled reports I built for production. The code is new, and the retailer and its data are synthetic. Run `python tools/run_pipelines.py analytics_sql` and `python -m pytest products/retail-analytics-sql`. Open /analytics/ to inspect each report and its SQL.

![The findings at the top of the reports page](docs/scorecard.png)

```mermaid
flowchart LR
    Calendar --> DuckDB
    Orders --> DuckDB
    Inventory --> DuckDB
    Catalog --> DuckDB
    Shipments --> DuckDB
    DuckDB --> Parquet --> API --> Dashboard
    DuckDB --> Checks
    SQL --> DuckDB
    SQL --> Dashboard
```

## What the page leads with

Reports are read by busy people, so the page opens with three problems, sized in dollars from the same data: products that sell in stores but are missing online, the online category losing the most against last year, and the stores that can't find items they are asked to pick. Any store with fewer than 200 allocated units is left out, because its rate is mostly luck. The amounts cover different periods, so they are never added up.

## Two worked examples in "Missing online"

The "Missing online" tab ends with two short examples from a **controlled simulation**, a separate invented history. They are labeled, and none of their figures enter the report's totals.

- **Same store count, different history.** Two sneakers are each in stock in 13 stores. One is sold in a single region and never had more than 13. The other once had 54. Only a product's own peak tells them apart, and a large fall is a signal to investigate, not proof of a problem.
- **How the original analysis worked.** One SKU's store sales for a day × its class's online share of total sales over the trailing seven days. The 90-day worklist uses a different ratio, online sales over store sales. For the same SKU, the page then shows its publication date and observed online sales over the next 30 complete days. Those sales are not claimed as added by publishing.

`assortment/examples.py` picks the SKUs by fixed rules from the tables a business could observe. The pipeline simulates that one class once (about 3 seconds) and writes `assortment-example.json`. `/api/analytics/assortment-gaps` returns it as `example`. [ASSORTMENT_DESIGN.md](ASSORTMENT_DESIGN.md) describes the simulation.

## Reporting choices

- Bind the simulator as-of date to each query. "Yesterday" is the as-of date itself, the latest complete day, as in the rest of the suite. Fiscal periods run through the as-of date. Each day maps to its fiscal LY date. Grouping sets separate enterprise totals, daily trends and department by source. Traffic joins only contribute to enterprise totals. Conversion and margin rate use sums.
- Rank stocked, active offline SKUs by 90-day store revenue times the class online-to-store sales ratio. Vendor items and items with clearance activity have distinct review queues. This estimate ignores substitution and channel-specific pricing.
- Compare eight fiscal order weeks for store nodes. Aggregate short units over allocated units before ranking. Inventory exceptions count inventory not found. The dashboard shows up to twenty items with short units per store.
- Keep fourteen fiscal order weeks by hierarchy, status, fulfillment type and node in Parquet. The chart aggregates across statuses and nodes. Cancellations retain their allocations.

## Evaluation through 2026-11-28

|Check|Result|
|---|---|
|Eligible planted styles found|45 of 45, 100% recall|
|Flagged styles planted|45 of 45, 100% precision across 209 SKU rows|
|Hotspots among top five|4 of 5, store 124 had closed|
|Enterprise sales|All ten period and vintage totals within zero cents|
|Coverage and units|Matched TY and LY day counts, no negative units|

The production systems scheduled daily refreshes into reporting tables for operations and executive dashboards. Here a manual run replaces local files. The current stock snapshot cannot reconstruct past assortment states. The full store ranking has no minimum volume filter; the takeaway does.

