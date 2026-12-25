# SPEC: category-search-ranking (package `catsearch_rank`, slug `category-search`)

## What the production system did (generic)
A batch job with two outputs for the website:
1. **Category tile ranking:** the browse taxonomy is a DAG (a category can sit under several parents). For each parent page it ranked child tiles using multiple signals (sales/demand, page traffic, click-through, recent momentum), rolling descendants up into ancestors **without double counting** items reachable by more than one path. An LLM audited the top tiers of the ranking and flagged odd results (with fallback when unavailable), and QA gates checked coverage, ties and stale nodes before publishing a versioned JSON feed.
2. **Search destinations:** routed site-search terms (synonyms, plurals, typos, model numbers, brand + product) to the best landing category with a graded confidence, based on click and order behavior after the search; ambiguous terms got low confidence and no forced redirect.
Runs used a lock so two instances never published at once.

## Build
1. `pipeline.py:run()`
   - DAG from `dim_site_category` / `dim_site_category_edge`; leaf categories map to classes.
   - Signals per category, last 13 weeks vs prior 13: online sales and orders (from order lines through class → leaf), visits and clicks (`fact_category_traffic`), CTR, momentum. Roll up to ancestors over the **set** of descendant leaves (each leaf counted once even when reachable twice).
   - Score = weighted, normalized blend (config). Rank children within each parent. Write `artifacts/category-search/category_tiles.json` (parent → ordered children with scores and signal breakdown).
   - Search routing: for each term in `dim_search_term`, a distribution over categories from `fact_search_clicks` (clicks plus 5× orders); confidence = top share, adjusted for volume. Add a fuzzy-match fallback (string similarity of term vs category titles, class nouns, brands and model numbers in `dim_product`) for low-volume terms. Labels: `redirect` (confidence ≥ 0.6), `suggest` (0.35–0.6), `no_action`. Write `search_destinations.json`.
   - LLM audit (optional): send the top 5 tiles of each top-level page and ask for anomalies as JSON; fallback = rule-based checks (e.g. a seasonal category ranked top out of season). Store flags.
   - QA module: every active leaf reachable from root, no cycles, no duplicate ranks, all redirect targets active. Results go to metrics.json.
2. `api.py`: `GET /tree` (DAG with scores), `GET /tiles/{category_id}`, `GET /search?q=` (live routing of any typed term using the same logic as the batch), `GET /metrics`.
3. `static/index.html`: left: an interactive taxonomy tree (multi-parent nodes marked); right: ranked tiles for the selected node with a signal breakdown bar. Search tab: type a query and see the destination, confidence, label and click distribution. QA/audit tab.

## Evaluation (tests; ground truth `search_terms`)
- Top-1 routing accuracy on non-ambiguous terms **≥ 85%**; the 3 ambiguous gift terms must not be `redirect`.
- Roll-up test: a parent's sales equal the sum over its **unique** descendant leaves (build a tiny DAG fixture with a shared child).
- QA passes on the generated data.
