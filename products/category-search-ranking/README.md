# Category and search ranking

Two website feeds rebuilt at demo scale: the order of category tiles on every browse page, and the landing page for each search term.

This is a public, simplified rebuild of a ranking and search-routing engine I built for production. The code is new, and the retailer and its data are synthetic.

![A search term routed to a landing category](docs/search-routing.png)

## Problem
The browse taxonomy is a graph, not a tree: a category can sit under several parents, so naive roll-ups count it twice. Site search gets typos, plurals, model numbers and vague gift queries, and redirecting the vague ones to the wrong page is worse than not redirecting.

## Approach
```mermaid
flowchart LR
  T[(taxonomy DAG)] --> S[signals.py<br/>unique-leaf roll-up] --> R[ranking.py<br/>sibling-normalised score]
  L[(order lines, page traffic)] --> S
  C[(clicks and orders after search)] --> RT[routing.py<br/>behaviour, then text]
  P[(model numbers, nouns, brands)] --> RT
  R --> A[audit.py<br/>LLM or rules] --> Q[qa.py gates] --> F[(JSON feeds)]
  RT --> Q
  I[(ideas.json<br/>written once by Gemini)] --> SH[shop.py] --> API[api.py]
  F --> API --> UI[static/index.html]
```

## Design decisions
- **Roll up over sets of leaves.** Sales and distinct orders come from one (category, leaf class) membership table, so two paths to a leaf count once and a multi-category order is one order.
- **Traffic is the page's own.** Visits and click-through are not summed from children.
- **Sibling normalisation.** A tile competes with its neighbours. The stored contributions add up to the score, so any rank can be explained.
- **Behaviour before text.** Clicks plus 5x orders give a distribution; confidence is the top share, discounted for thin volume. Text matching only covers thin or unseen terms and is trusted less.
- **Vague needs get saved answers.** "Gift for dad" fits no single page. Gemini chose categories for common needs once, offline (`ideas.json`); tests check that every pick exists and is on sale. A search never calls a model, and a confident route is never overridden.
- **One router** serves the batch and the live API.
- **The audit is advisory.** Without `GEMINI_API_KEY` it runs fixed rules; model output is accepted only for tiles it was shown.
- **Safe publishing.** A lock file, QA gates (no cycles, leaves reachable, unique ranks, active redirect targets), then file swaps.

## Results (as of 2026-11-28)
| Check | Result | Target |
|---|---|---|
| Top-1 routing accuracy, 438 unambiguous terms | 100% | at least 85% |
| 3 ambiguous gift queries redirected | 0 (1 no action, 2 suggest) | 0 |
| Parent sales equal the sum of unique leaves | pass | pass |
| Publish gates | 6 of 6 | all |
| Searches that are not a category name | 80%, followed by about $303K of online sales in 90 days | |

The 100% is mostly a statement about the data: the synthetic clicks lean clearly towards the intended category. It shows the pipeline is wired correctly, not that real search routing is this easy. Terms typed live that are not in the log depend on text matching and are much weaker (for example "yoga mat" finds nothing, because the catalog has none).

Run: `python tools/run_pipelines.py catsearch_rank` (under 1 s), then optionally `python -m catsearch_rank.planted`.

The sales figure multiplies the orders after each search by that category's average order value. It is what passes through search, not what better routing would add.

## Limits
- Saved answers cover the needs someone thought of. Their quality was read by a person, not measured with shoppers.
- Ranking weights are hand set; there is no click-position debiasing or online test.
- Everyday words such as "shoes" or "wall art" come from a short hand-written synonym list in `config.yaml`. Beyond that list and the saved answers there is no semantic matching.
- Momentum compares consecutive 13-week windows, so it reflects season as much as trend.
- The live fuzzy match scans the whole vocabulary, which is fine at this size only.

## What the production version did differently
It ran on a schedule against a cloud warehouse with far larger taxonomy and search logs, published versioned feeds consumed by the website, and had merchandisers review audit findings before changes went out.
