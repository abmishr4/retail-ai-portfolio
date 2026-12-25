# Also Bought

The page lives at `/also-bought/`. A shopper considering a product can pick extras, change the total and explore alternatives. A merchant can inspect which candidates the rules rejected.

![A product with its suggested basket](docs/product-page.png)

## What the baskets show

At the synthetic retailer, baskets with at least one listed complement averaged **$156.54** versus **$148.59** without one, a difference of **$7.95**. A listed complement appeared in 28,448 of 472,024 product–order observations (6.03%).

For each product with both groups, subtract the average order value without an extra from the average with one. Weight each gap by that product’s orders with an extra. Both displayed averages use these same weights. Products missing either group still count toward the match rate.

Each order counts once per distinct anchor with a bundle, even if several extras match. A single order can contribute to several anchors. We sum actual line sales, including all quantities, before grouping. The shopping total instead uses one unit of each checked item plus the anchor at list price. Changing the selection leaves the historical comparison intact.

This association uses the same history that generated the bundles. Larger orders have more chances to match, prices differ across products, and the extra itself contributes to order value. Incremental revenue would require an experiment.

## Architecture

~~~mermaid
flowchart LR
  Orders[Online order lines] --> Mining[Distinct styles and class pairs]
  Mining --> Scores[Pair scores]
  Scores --> Export[pairs.parquet for Next Purchase]
  Scores --> Rules[Eligibility and selection]
  Catalog[Catalog and DC stock] --> Rules
  Rules --> Lists[Recommendations and rejection log]
  Lists --> Basket[Basket measures]
  Mining --> Basket
  Basket --> API[FastAPI]
  Lists --> API
  API --> Shop[Product page]
~~~

- Mine three years through the business date, excluding orders with more than 30 distinct styles. Export all 134,812 pairs with at least three orders. The raw anchor_style_id, rec_style_id, co_count, confidence and lift columns remain available to Next Purchase.
- The expected count under independence equals co-count divided by raw lift. Add 15 to both observed and expected counts before dividing. This pulls sparse ratios toward one. Require at least 12 orders and the selected adjusted lift. Score with log adjusted lift, confidence, log count and class affinity.
- Fill up to three bundle positions from other classes. Direct evidence comes first, followed by explicitly labeled popular styles from classes with basket lift of at least 1.2. The basket takes one item per category before it repeats one, and prefers the product's own division, since a grill and a dress sell together only because it is summer. That cut extras from another division from 592 to 258 of 2,091. Same-class alternatives have a separate limit of three. Category relationships can reflect seasonality.
- Require active online stock, enforce the 1.5× price ceiling, remove near duplicates and penalize repeated brands. The full 12-item export also includes remaining matches and popularity fills. Generic bestsellers never qualify as extras. No price exceptions were needed.
- Of 916 sellable products, 694 have three extras, seven have one or two, and 215 have none. The sock example has no qualifying extra. Another sock pack shared 615 orders with it. We treat that as a repeat buy, not a basket builder. The other pack is also offline.

We set `prior_orders` (15), `min_pair_orders` (12) and `per_class_candidates` (30) by hand. Only the adjusted lift threshold was selected on validation data. The scoring weights were first compared on the latest window, so treat its figure as slightly optimistic.

## Evaluation through 2026-11-28

For each eligible anchor in a later online order containing multiple styles, a hit means another style appeared anywhere in the full top 12. The baseline uses a common list ranked by prior sales units. Pair counts and popularity stop at each cutoff. Historical inventory snapshots at style level are unavailable, so both methods use current eligibility.

| Window | Cases | Model | Bestsellers |
| --- | ---: | ---: | ---: |
| Aug 9 – Oct 3, selection | 37,799 | 15.86% | 15.06% |
| Oct 4 – Nov 28, previous model | 38,479 | 15.57% | 17.10% |
| Oct 4 – Nov 28, revised model | 38,479 | 16.12% | 17.10% |

The earlier window scored adjusted lift thresholds 1.4, 1.6 and 1.8 at 15.79%, 15.80% and 15.86%. The pipeline takes the highest validation hit rate before scoring the latest window. Bestsellers still win by 0.98 percentage points. The holdout measures the full export, so it cannot establish bundle performance alone.

Eligible planted partner recall stayed at **182/182 (100%)** before and after. Complement-class coverage rose from 99.01% to 99.67% across 304 anchors. All 916 anchors received 12 distinct sellable recommendations. The separate planted evaluation reads the answer key and tags its results with the run ID. The API ignores stale results.

## Run and inspect

From the repository root with the project environment active, run these commands.

~~~sh
python tools/run_pipelines.py also_bought next_purchase
python -m pytest products/also-bought-recs products/next-purchase-recs
~~~

Settings and frozen previous results live in config.yaml. The batch writes pairs, recommendations, filtered candidates, basket summaries and metrics under artifacts/also-bought/. Under /api/also-bought/, GET examples returns the illustrated shortcuts, styles/search?q= searches the catalog, style/{style_id} returns details, recs/{style_id} includes section labels and basket statistics, and metrics reports the run and evaluation. A missing bundle returns a null basket.

## Limits

- The data is synthetic with pairs planted in it, so planted-pattern scores are an upper bound.
- The model trails a bestseller list on later baskets.
- Almost a quarter of products have no bundle, because no pair clears the evidence and price rules.

## What the production version did differently

The production batch published a versioned recommendation table alongside a serving export. This demo stages local files, assigns a run ID and checks coverage, eligibility and bundle separation before replacing the files. The page shows a limited rejection log. It has no live cart, exposure tracking or experiment assignment.
