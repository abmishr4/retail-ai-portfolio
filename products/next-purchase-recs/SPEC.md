# SPEC: next-purchase-recs (package `next_purchase`, slug `next-purchase`)

## What the production system did (generic)
A weekly batch engine for loyalty members active in the last 365 days that produced deduplicated, multi-intent product recommendations per customer (up to about 80, served in ranked slots). Intents:
- **Buy again:** replenishable items the customer buys on a cadence, timed by their personal interval.
- **Complement:** items that go with recent purchases, from the also-bought pair graph.
- **Upgrade:** a better/best-tier style in a class where the customer bought the entry tier.
- **Discover:** popular items in the customer's preferred divisions that they haven't bought.
A decision policy allocated slots across intents. A safety/affinity gate blocked inappropriate recommendations (e.g. kids items to customers with no kids-category history, or items just bought that aren't replenishable). Everything was deduplicated at style level, kept to in-stock online items, and run through a point-in-time backtest before release.

## Build
1. `pipeline.py:run()`. Depends on `artifacts/also-bought/pairs.parquet` (run that pipeline first; if it is missing, compute a minimal pair table yourself).
   - Customer features at a cutoff date (default = as-of): recency, frequency, monetary value, division mix, tier history per class, and per-style purchase intervals.
   - Candidate generators (one module each): `buy_again` (style bought ≥ 2 times; next due date = last + median interval; score by how close to due), `complement`, `upgrade`, `discover`.
   - Decision policy: slot quotas per intent (config), score normalization within intent, global rank; dedupe by style; rules: active and online, in stock, not bought in the last 30 days unless replenishable.
   - Safety gate (separate module): division/department affinity checks, with every block logged with a reason.
   - Output `artifacts/next-purchase/recs.parquet` (customer_id, rank, style_id, intent, score, reason, due_date) for the top 20 per customer, plus `metrics.json`.
   - **Point-in-time backtest:** cutoff = as-of − 56 days, build features only from data before the cutoff, then measure hit rate@20 (any recommended style purchased in the next 56 days) vs a popularity baseline. Store in metrics.json.
2. `api.py`: `GET /customers/sample` (20 interesting customers: replenishers, upgraders, multi-division), `GET /customers/{id}` (profile plus purchase timeline), `GET /recs/{customer_id}`, `GET /metrics`.
3. `static/index.html`: pick or search a customer → profile card (tier, divisions, RFM) → purchase timeline chart → recommendations grouped by intent with reasons and due dates. A "gate" panel shows blocked candidates. A metrics tab shows backtest vs baseline and intent mix.

## Evaluation (tests; ground truth)
- `replenishment` customers: their style appears as a buy-again rec for **≥ 80%** (if it is active and online at the cutoff).
- `upgrades`: at a cutoff between first purchase and upgrade, **≥ 60%** get an upgrade-intent rec in the same class at a higher tier.
- Backtest hit rate@20 **beats the popularity baseline**; report both.
- No recs for blocked/offline styles; no duplicates per customer.
