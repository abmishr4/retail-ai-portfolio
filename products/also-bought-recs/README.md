# Also Bought

The page lives at `/also-bought/`. A shopper considering a product can pick extras, change the total and explore alternatives. A merchant can inspect which candidates the rules rejected.

![A product with its suggested basket](docs/product-page.png)

## What the baskets show

At the synthetic retailer, baskets with at least one listed complement averaged **$148.94** versus **$140.09** without one, a difference of **$8.85**. A listed complement appeared in 62,751 of 984,477 product–order observations (6.37%). The gap varies by product and can be negative: for the sneaker below, orders averaged $143.72 with a listed extra and $145.81 without.

For each product with both groups, subtract the average order value without an extra from the average with one. Weight each gap by that product’s orders with an extra. Both displayed averages use these same weights. Products missing either group still count toward the match rate.

Each order counts once per distinct anchor with a bundle, even if several extras match. A single order can contribute to several anchors. We sum actual line sales, including all quantities, before grouping. The shopping total instead uses one unit of each checked item plus the anchor at list price. Changing the selection leaves the historical comparison intact.

This association uses the same history that generated the bundles. Larger orders have more chances to match, prices differ across products, and the extra itself contributes to order value. Incremental revenue would require an experiment.

## One ranking decision

Style 10327, a $63.99 sneaker, sold in 8,300 store and online baskets. Two add-ons cost $14.99 each.

| Add-on | Sneaker baskets | Share of sneaker baskets | Share of all baskets | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Shoe cleaner kit | 211 | 2.54% | 2.53% | 1.00× |
| Sock 6-pack | 196 | 2.36% | 0.89% | 2.64× |

The cleaner has the higher count, but it sells at the same rate without the sneaker. It is popular, not related, so it fails the adjusted lift minimum. The socks rank third. The batch writes these figures to `metrics.json` under `example`, and the page hides the note if a later run no longer shows the contrast. All three of the sneaker's extras are sock packs, because no other category qualifies.

## Architecture

~~~mermaid
flowchart LR
  Orders[Store and online order lines] --> Mining[Distinct styles and class pairs]
  Mining --> Scores[Pair scores]
  Online[Online order lines only] --> Export[pairs.parquet for Next Purchase]
  Scores --> Rules[Eligibility and selection]
  Catalog[Catalog and DC stock] --> Rules
  Rules --> Lists[Recommendations and rejection log]
  Lists --> Basket[Basket measures]
  Mining --> Basket
  Basket --> API[FastAPI]
  Lists --> API
  API --> Shop[Product page]
~~~

- Mine three years of store and online orders through the business date, excluding orders with more than 30 distinct styles. That gives 273,794 pairs with at least three orders. Only products sold online can be recommended.
- Mine the online orders again with the same code for `pairs.parquet`, the export Next Purchase reads. It holds 134,812 pairs. `mining.channels` and `mining.feed_channels` in config.yaml set the two scopes. The raw anchor_style_id, rec_style_id, co_count, confidence and lift columns remain available to Next Purchase.
- The expected count under independence equals co-count divided by raw lift. Add 15 to both observed and expected counts before dividing. This pulls sparse ratios toward one. Require at least 12 orders and the selected adjusted lift. Score with log adjusted lift, confidence, log count and class affinity.
- Fill up to three bundle positions from other classes. Direct evidence comes first, followed by explicitly labeled popular styles from classes with basket lift of at least 1.2. The basket takes one item per category before it repeats one, and prefers the product's own division, since a grill and a dress sell together only because it is summer. Extras from another division are 180 of 2,010. Same-class alternatives have a separate limit of three. Category relationships can reflect seasonality.
- Require active online stock, enforce the 1.5× price ceiling, remove near duplicates and penalize repeated brands. The full 12-item export also includes remaining matches and popularity fills. Generic bestsellers never qualify as extras. No price exceptions were needed.
- Of 916 sellable products, 666 have three extras, eight have one or two, and 242 have none. The sock example has no qualifying extra. Another sock pack shared 1,469 orders with it. We treat that as a repeat buy, not a basket builder. The other pack is also offline.

We set `prior_orders` (15), `min_pair_orders` (12) and `per_class_candidates` (30) by hand. Only the adjusted lift threshold was selected on validation data. The scoring weights were first compared on the latest window, so treat its figure as slightly optimistic.

## Evaluation through 2026-11-28

For each eligible anchor in a later online order containing multiple styles, a hit means another style appeared anywhere in the full top 12. The baseline uses a common list ranked by prior sales units. Pair counts and popularity stop at each cutoff. Historical inventory snapshots at style level are unavailable, so both methods use current eligibility.

| Window | Cases | Model | Bestsellers |
| --- | ---: | ---: | ---: |
| Aug 9 – Oct 3, selection | 37,799 | 16.25% | 15.06% |
| Oct 4 – Nov 28, previous version, online baskets | 38,479 | 16.12% | 17.10% |
| Oct 4 – Nov 28, store and online baskets | 38,479 | 16.50% | 17.10% |

The earlier window scored adjusted lift thresholds 1.4, 1.6 and 1.8 at 16.05%, 16.17% and 16.25%. The pipeline takes the highest validation hit rate before scoring the latest window. Bestsellers still win by 0.60 percentage points. The holdout measures the full export, so it cannot establish bundle performance alone.

Eligible planted partner recall stayed at **182/182 (100%)** before and after. Complement-class coverage stayed at 99.67% across 304 anchors. All 916 anchors received 12 distinct sellable recommendations. The separate planted evaluation reads the answer key and tags its results with the run ID. The API ignores stale results.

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
- Next Purchase still reads pairs from online orders only.
- About a quarter of products have no bundle, because no pair clears the evidence and price rules.

## What the production version did differently

The in-house association-rules version learned from store and online orders. It delivered 5% more units per order than an outside vendor's recommendations in a 50/50 website A/B test across selected categories. A later version used association rules plus SVD, chosen over a two-tower network because the top-four picks were similar and refreshes were cheaper and faster. The A/B result belongs to the first version, and nothing on this page measures it.

Production used relative price and basket evidence together to give affordable accessories more weight. Where direct purchase history was thin, SVD helped find candidates. This demo ranks on basket evidence, uses price only as a ceiling and has no SVD step.

The production batch published a versioned recommendation table alongside a serving export. This demo stages local files, assigns a run ID and checks coverage, eligibility and bundle separation before replacing the files. The page shows a limited rejection log. It has no live cart, exposure tracking or experiment assignment.
