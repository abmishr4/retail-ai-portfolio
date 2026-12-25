# SPEC: retail-analyst-agent (package `analyst_agent`, slug `analyst`). Built by the lead agent.

## What the production system did (generic)
A conversational analytics assistant for merchants and executives (FastAPI + LLM + warehouse + Plotly). It answered questions on omnichannel sales, inventory, marketing funnel, pricing mix and fulfillment with executive-ready answers. Core pieces:
- **Prompt router / complexity classifier:** simple lookups go straight to SQL templates; analytical "why" questions go to a multi-step pipeline; out-of-scope requests are refused politely; follow-ups inherit context (period, scope).
- **Date resolver:** an authoritative business clock and fiscal calendar ("last week", "MTD", "since Black Friday", typos), always with an LY counterpart.
- **Domain sub-agents:** sales and merchandise, e-commerce demand and funnel, promotions/price mix, fulfillment, customer. Each produces a structured evidence pack from fixed, parameterized SQL.
- **Analysis chain:** comp tree (Sales = Orders × AOV; AOV = AUR × UPT), price-type mix (regular/promo/clearance), sibling-category check, marketing-channel attribution (visits, conversion, RPV), fulfillment mix and geography, then **key-driver analysis** decomposing a change into contributions.
- **Validator / reconciliation:** every number in the narrative must trace to the evidence; totals reconcile; consistent formatting (magnitude scaling, signed %/bps).
- **Visual planner:** picks charts, stat tiles and tables per answer; streamed to the UI with a reasoning trace.
- **Memory:** per-session context for follow-ups.

## Build (simplified)
Deterministic core with an optional LLM for intent parsing and narrative wording; demo prompts showcase the planted YoY driver and cold snap. Endpoints: `POST /ask` (streams events: trace → tiles → charts → tables → narrative), `GET /suggestions`, `GET /session/{id}`. An eval set of about 40 questions with expected routing, period and key numbers.
