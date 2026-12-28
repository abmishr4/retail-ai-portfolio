# SPEC: also-bought-recs (package `also_bought`, slug `also-bought`)

## What the production system did (generic)
A batch engine that produced exactly N ranked "customers also bought" products for every eligible, sellable style on the website. It mined basket co-occurrence from about 3 years of store and online orders at **style** level (not SKU), blended the direct pair signal with weaker category-level affinity, then applied a separate business-rules layer: in stock online, active, price ceiling (a recommendation no more than ~1.5× the anchor's price), no near-duplicates of the anchor, brand/class diversity. Coverage gaps were filled with labeled fallbacks (category bestsellers). Each run had a unique run id, wrote a versioned table plus a serving export, and ran QA checks (row counts, coverage, no self-recs) before publishing.

## Build
1. `pipeline.py:run()`
   - Baskets: store and online orders (`mining.channels`), last 3 years to the as-of date, distinct styles per order; skip baskets with more than 30 styles.
   - Pair stats per directed pair (A → B): co-count, support, confidence P(B|A), lift; at least 3 co-occurrences.
   - Score: weighted blend of log-scaled lift, confidence and co-count (weights in a `config.yaml`), plus a small class-affinity prior learned from class-level co-occurrence.
   - Rules layer (separate module): B active and online on the as-of date (`dim_online_catalog`), DC on-hand > 0 (`fact_inventory_snapshot`, DC rows), price ceiling 1.5× anchor list price, B ≠ A, at most 3 recs from the same class as the anchor, MMR-style brand diversity.
   - Fallbacks: fill to N = 12 with bestsellers from complementary classes, then the anchor's division; every row has `strategy` ∈ {co_purchase, class_affinity, fallback_bestseller}.
   - Reason codes graded by evidence ("Frequently bought together, 214 orders", "Popular with this category", ...).
   - Outputs in `artifacts/also-bought/`: `recs.parquet` (anchor_style_id, rank, rec_style_id, score, strategy, reason, co_count, confidence, lift), `pairs.parquet` (all scored pairs from online orders only, `mining.feed_channels`, for next-purchase-recs), `metrics.json` (coverage, strategy mix, eval results, run_id, QA results).
2. `api.py`: `GET /styles/search?q=` (name, brand, model number), `GET /recs/{style_id}`, `GET /metrics`, `GET /style/{style_id}` (details plus price, inventory, online flag).
3. `static/index.html`: search box → anchor card → 12 recommendation cards (image placeholder made from class initials, name, brand, price, strategy badge, score bar, reason). A "rules applied" panel shows what the rules layer filtered out for this anchor and why. A metrics tab shows coverage, strategy mix and evaluation. Clicking a rec makes it the new anchor.

## Evaluation (tests/test_eval.py; reads ground truth)
- Planted `style_partners`: partner appears in the anchor's top 12 for **≥ 70%** of anchors (when the partner passes the rules).
- `class_complements`: for anchors in a class with complements, **≥ 80%** have at least one complement-class rec in the top 12.
- Coverage: 100% of active online styles have 12 recs. No self-recs. No recs that are offline or out of stock.
- Report the numbers in README and metrics.json.

## Out of scope
Real-time serving, embeddings, A/B testing claims.
