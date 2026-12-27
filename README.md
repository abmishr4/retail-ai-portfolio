# Retail AI Portfolio

Seven retail AI products I built and ran in production, **rebuilt at demo scale** so anyone can read the code and run them. These are public, sanitized versions of work I did for a US retailer, which I leave unnamed: the code is newly written and nothing comes from the employer's data. They keep the architecture and the hard parts, and run on one synthetic retailer generated for this repo. A separate Next Purchase test checks the method on real orders.

**[Open the live demo](https://abmishra.in)**. The first visit can take about 20 seconds while the site wakes up.

![Landing page of the portfolio](web/docs/landing.png)

| Product | What it does | Tested result |
|---|---|---|
| [Retail Analyst Agent](products/retail-analyst-agent) | Answers plain-English business questions with charts, drivers and the SQL behind them | Names all 3 planted causes of a sales decline |
| [Also-Bought Recommendations](products/also-bought-recs) | Product-page recommendations from baskets, with a separate rules layer | Finds 100% of planted product pairs, but trails a bestseller list on later baskets (16.1% vs 17.1%) |
| [Next-Purchase Recommendations](products/next-purchase-recs) | Buy-again, complement and upgrade ideas per customer, behind a safety gate | $33K in missing repeat sales, 41.5% hit rate vs 37.6% for bestsellers |
| [Category & Search Ranking](products/category-search-ranking) | Ranks a browse taxonomy with shared categories and routes search terms | All 438 clear search terms routed correctly; saved answers for vague needs |
| [Demand Forecasting](products/demand-forecasting) | Daily sales by division, split down to classes | Beats the seasonal baseline in 4 of 4 divisions; single models beat the stacked one, so it isn't published |
| [Fulfillment Forecasting](products/fulfillment-forecasting) | Units shipped per day at chain, region and store level | Chain error 6.9% vs 8.0% for the baseline |
| [Retail Analytics Reports](products/retail-analytics-sql) | SQL scorecard, assortment gaps, short picks and allocation | Finds all 45 planted assortment gaps, with no false alarms |

These results come from clean synthetic data, so they show that the methods work as designed. They don't predict real-world accuracy. Each product's README covers its method, tests and limits.

## Architecture
```mermaid
flowchart LR
  G[retail_sim<br/>synthetic retailer] --> D[(parquet<br/>19 tables)]
  D --> P[batch pipelines<br/>recs · ranking · forecasts · SQL]
  P --> A[(artifacts)]
  D --> S[FastAPI hub]
  A --> S
  S --> U[product UIs<br/>shared design system]
```
- **One container** (FastAPI) serves every product UI and JSON API. Plain HTML/JS, Plotly, no build step.
- **DuckDB** over parquet stands in for the warehouse; SQL is written in a portable, BigQuery-compatible style.
- **The LLM is optional.** Every Gemini call has a deterministic fallback, so the demos run with no API key.
- **Evaluation against planted truth.** The generator plants known patterns (product affinities, replenishment cycles, assortment gaps, short-pick hot spots, a YoY driver), and products are tested on recovering the ones that apply to them.

## Ask Abhishek
The home page is a live Gemini chat about my work ([web/ask_me](web/ask_me)). It answers only from an approved list of facts and names the facts behind each answer. Before an answer is shown, code checks its numbers, tools, claims and wording against those facts. It gets one correction, then a saved answer takes over, labelled as saved. For a job post, code works out the fit verdict from the needs the model lists. Requests for general help are turned away. The site does not store or log what visitors type; questions go to Google to be answered. `python -m ask_me.evaluate` asks it 50 questions for a person to judge.

## The synthetic retailer
`packages/retail_sim`: a seeded generator for a fictional general-merchandise retailer with 60 stores in 21 markets, 60K customers, 1,100 styles, 4 years of daily history on a 4-5-4 fiscal calendar, and about 2.4M order lines across store and online channels. It is deterministic and builds in about 15 seconds. Schema and metric definitions: [SCHEMA.md](packages/retail_sim/SCHEMA.md).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
make data pipelines serve                           # then open http://localhost:8000
```
Deployment to Google Cloud Run: [docs/DEPLOY.md](docs/DEPLOY.md).

On Windows without `make`, see the commands in [AGENTS.md](AGENTS.md#commands-windows-run-from-repo-root-with-the-venv).

## Honesty notes
The retailer is synthetic and every name in it is fictional. The one real dataset is [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) by Daqing Chen, from the UCI Machine Learning Repository, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and cleaned by `tools/build_online_retail.py`. Product pictures are AI-generated. No employer data, code, schemas or business rules are included. Evaluation numbers on the synthetic retailer describe recovery of planted patterns in synthetic data. They are not claims about production impact.

The original two Streamlit demos are kept in [`archive/`](archive) for history.

---
Abhishek Mishra · [LinkedIn](https://www.linkedin.com/in/abmishr4/)
