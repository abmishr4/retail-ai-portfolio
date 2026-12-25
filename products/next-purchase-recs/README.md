# Next-purchase recommendations

A batch engine that gives every active loyalty member a ranked, deduplicated slate of up to 20 styles across four intents, rebuilt at demo scale on the synthetic retailer.

This is a public, simplified rebuild of a personalization engine I built for production. The code is new, and the retailer and its data are synthetic.

![Repeat sales that went missing in a year](docs/member-page.png)

## Problem
"Popular items" ignores what a member already does. The useful answers differ by intent: restock what runs out, add what goes with a recent purchase, step up from an entry-level item, or try something new. Some statistically strong suggestions are still wrong to show.

## Approach
```mermaid
flowchart LR
  H[(Identified order lines up to the cutoff)] --> D[data.py] --> F[features.py<br/>RFM, divisions, cadence, tiers]
  F --> C1[buy_again] & C2[complement] & C3[upgrade] & C4[discover]
  P[(also-bought pairs.parquet)] --> C2
  C1 & C2 & C3 & C4 --> G[gate.py<br/>affinity and safety, logged] --> Y[policy.py<br/>quotas, normalise, dedupe]
  Y --> A[(artifacts/next-purchase)] --> API[api.py] --> UI[static/index.html]
```

## Design decisions
- **One place for point-in-time safety.** `data.py` loads nothing after the cutoff; every later step reads only its tables.
- **The backtest mines its own pair graph** (`pairs.py`). The published also-bought pairs include orders up to today, so using them at an earlier cutoff would leak.
- **One module per intent** with a common output shape.
- **The gate is separate from scoring**: Kids, Womens and Mens items need history in that group, durables bought in the last 30 days are not repeated, and every block is stored with its reason.
- **Quotas, then competition.** Each intent has guaranteed slots; unused ones go to the next best score.
- **Set-based SQL.** About 50,000 members are scored in DuckDB without per-member Python loops.

## Results (as of 2026-11-28)
| Check | Result | Target |
|---|---|---|
| Planted replenishers whose item appears as buy-again (8,463) | 96.0% | at least 80% |
| Planted upgrade journeys the rules allow, anticipated between the two purchases (1,131) | 89.7% | at least 60% |
| All planted upgrade journeys, including those withheld on purpose (1,800) | 56.3% | shown for honesty |
| Backtest hit rate@20, 56 days after 2026-10-03 | 41.5% (20,687 returning members) | popularity baseline: 37.6% |

Run: `python tools/run_pipelines.py next_purchase` (about 11 s, including the backtest), then optionally `python -m next_purchase.planted` for the planted-journey scores.

## What the missing repeats are worth
The page uses `opportunity.py` on the invented retailer. After checking for similar purchases, contact consent and online availability, it estimates $32,788.69 in missing repeats over 364 days. This is not a forecast of recoverable revenue.

## Separate check of the method on real orders
`real_opportunity.py` checks the timing and season rules on [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (Daqing Chen, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), a real UK online gift shop. In the 364 days to 9 December 2011, among identified retail customers:

| Step | Value |
|---|---|
| Repeat purchases due | £1.88M |
| Came back on time (within 125% of the usual gap) | £825K |
| Came back late, within a full extra gap | £251K |
| The item was out of season or gone: everyone's purchases of it fell by more than half | £246K |
| Too recent to tell | £127K |
| **Missing** | **£428K, 7.2% of sales** |

Of the 1,219 customers behind it whom we could follow for 90 more days, 82% shopped again.

Two early versions of this number were wrong, and the fixes are the interesting part. Counting every overdue repeat included customers who came back late on their own. Counting everyone who stopped included people who had simply reached the end of a season.

Buyers with a median order of 500 units or more are treated as wholesale and left out, though some small traders remain. None of this shows how much a reminder would win back.

## Limits
- Stock is only known on the as-of date, so the backtest ignores inventory and reconstructs online status from `offline_since`.
- Blend weights and quotas are hand set, not learned.
- The backtest counts any purchase of a recommended style. It cannot say the recommendation caused it, and buy-again is the largest single source of hits, which members might well have bought anyway.
- The planted journeys are cleaner than real behaviour, so those two scores are upper bounds.
- The gate uses department groups only; a real one would be broader and owned with legal and merchandising.

## What the production version did differently
It ran weekly on a cloud warehouse, served a larger slate into ranked website and marketing slots, and applied a wider set of business and safety policies, with release gated on the backtest.
