# Also-bought recommendations

Twelve ranked "customers also bought" products for every sellable style, rebuilt at demo scale on the synthetic retailer.

This is a public, simplified rebuild of a product recommendation engine I built for production. The code is new, and the retailer and its data are synthetic.

![Recommendations for one product, with reasons](docs/product-page.png)

## Problem
A product page needs a full, sensible carousel for every item on sale, including slow sellers with little history. Raw co-occurrence alone recommends bestsellers, unbuyable items and near-copies of the product being viewed.

## Approach
```mermaid
flowchart LR
  O[(Online orders, 3 years)] --> M[mining.py<br/>style and class pairs]
  M --> S[scoring.py<br/>lift, confidence, count, class prior]
  S --> E[engine.py<br/>pairs, then labelled fallbacks]
  R[rules.py<br/>eligibility, price, diversity] --> E
  C[catalog.py<br/>online, active, DC stock] --> R
  E --> Q[qa.py publish gates] --> A[(artifacts/also-bought)] --> API[api.py] --> UI[static/index.html]
```

## Design decisions
- **Style level, not SKU.** Shoppers browse styles, and sizes and colors would split the evidence.
- **Scoring and rules are separate.** `scoring.py` says what goes together; `rules.py` says what may be shown. Every removal is logged with a reason and shown in the UI.
- **Signals are normalised per anchor**, so a slow seller's best partner counts as much as a bestseller's.
- **Honest fallbacks.** Each row is `co_purchase`, `class_affinity` or `fallback_bestseller`, and the reason text never claims more than that. If a very cheap anchor cannot be filled under the price ceiling, the remaining slots are the cheapest sellable items, flagged `price_relaxed` (none were needed on the current data).
- **All settings live in `config.yaml`.**
- **Publish gates.** Coverage, exactly 12, no self or duplicate recommendations, all sellable. A failed run leaves the previous tables in place. Files are staged, then swapped in.

## Results (as of 2026-11-28)
| Check | Result | Target |
|---|---|---|
| Planted partner found in the anchor's top 12 (182 eligible pairs) | 100% | at least 70% |
| Anchors in complement classes with a complement in the top 12 (304) | 99.0% | at least 80% |
| Coverage of sellable styles (916) with 12 recommendations | 100% | 100% |
| Temporal holdout hit rate@12, all companion items | 15.6% | bestseller list: 17.1% |
| Temporal holdout hit rate@12, companions outside the top 50 | 10.5% | a global list cannot reach these |

The holdout result is reported as it came out: **a single global bestseller list beats this model on raw next-item hit rate.** In this dataset many basket lines are popular staples added regardless of the anchor, and the price ceiling also removes expensive companions. The model's value is relevance to the item being viewed, which the planted-pattern checks and long-tail row measure. The weights in `config.yaml` were compared on this same holdout, so treat that figure as slightly optimistic.

Run: `python tools/run_pipelines.py also_bought` (about 3 s), then optionally `python -m also_bought.planted` to add the planted-pattern scores to the metrics tab.

## Limits
- Batch only; inventory is a single as-of snapshot, so the holdout uses today's stock for past recommendations.
- No personalisation and no sequence or embedding model.
- The synthetic data has simpler co-purchase behaviour than real shopping, so the planted-pattern scores are an upper bound.
- Nothing here measures revenue impact; that needs an online experiment.

## What the production version did differently
It ran on a cloud warehouse on a schedule, wrote versioned tables and a serving export consumed by the website, and applied a larger set of merchant rules maintained with the business.
