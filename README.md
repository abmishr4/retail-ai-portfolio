# Retail AI Portfolio

Seven retail AI products I built and ran in production, **rebuilt at demo scale** so anyone can try them and read the code. The originals run on proprietary data. These keep the architecture and the hard parts, and run on one synthetic retailer generated for this repo.

| Product | What it does | Status |
|---|---|---|
| [Retail Analyst Agent](products/retail-analyst-agent) | Conversational analytics: plain-English questions → charts, drivers and reasoning | In build |
| [Also-Bought Recommendations](products/also-bought-recs) | Product-page recs from baskets, with a separate business-rules layer | In build |
| [Next-Purchase Recommendations](products/next-purchase-recs) | Per-customer buy-again, complement and upgrade recs with a safety gate | In build |
| [Category & Search Ranking](products/category-search-ranking) | Ranks a multi-parent browse taxonomy; routes search terms to landing pages | In build |
| [Demand Forecasting](products/demand-forecasting) | Daily division forecast with a stacked ensemble, split to classes | In build |
| [Fulfillment Forecasting](products/fulfillment-forecasting) | Shipment volume at chain, region and store level with maturity gating | In build |
| [Retail Analytics Reports](products/retail-analytics-sql) | SQL scorecard, assortment gaps / missed sales, short picks, allocation | In build |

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
- **Evaluation against planted truth.** The generator plants known patterns (product affinities, replenishment cycles, assortment gaps, short-pick hot spots, a YoY driver) and every product is tested on recovering them.

## The synthetic retailer
`packages/retail_sim`: a seeded generator for a fictional general-merchandise retailer with 60 stores in 21 markets, 60K customers, 1,100 styles, 4 years of daily history on a 4-5-4 fiscal calendar, and about 2.4M order lines across store and online channels. It is deterministic and builds in about 15 seconds. Schema and metric definitions: [SCHEMA.md](packages/retail_sim/SCHEMA.md).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
make data pipelines serve                           # then open http://localhost:8000
```
On Windows without `make`, see the commands in [AGENTS.md](AGENTS.md#commands-windows-run-from-repo-root-with-the-venv).

## Honesty notes
All data is synthetic and every name is fictional. No employer data, code, schemas or business rules are included. Evaluation numbers describe recovery of planted patterns in synthetic data. They are not claims about production impact.

The original two Streamlit demos are kept in [`archive/`](archive) for history.

---
Abhishek Mishra · [LinkedIn](https://www.linkedin.com/in/abmishr4/)
