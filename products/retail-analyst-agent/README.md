# Retail Analyst Agent

Ask a business question in plain English and get the number, what drove it, and the queries behind it.

This is a public, simplified rebuild of a conversational analytics system I built for merchants and executives. The code is new, and the retailer and its data are synthetic.

![Answer to "Why is online Small Appliances down over the last 6 weeks?"](docs/driver-answer.png)

## The problem

Business users ask "why is this down?", and the answer usually means an analyst slicing the data by hand. An LLM connected straight to a warehouse is fast, but it can pick the wrong dates, invent a join or misquote a number, and nobody can tell from the reply.

This agent keeps the conversation and removes the guessing. Rules and governed SQL produce every number. An LLM is optional, and it can only parse unusual wording or reword a finished summary.

## How it works

```mermaid
flowchart LR
  Q[Question] --> R[Router<br/>intent, metric, scope]
  R --> D[Date resolver<br/>fiscal calendar, last year]
  R -->|out of scope| X[Refusal with a reason]
  D --> A[Analysis<br/>fixed, parameterized SQL]
  A --> V[Validator<br/>parts must equal the whole]
  V --> W[Writer and visual planner]
  W --> U[Streamed answer<br/>tiles, charts, table, SQL]
  M[(Session memory)] <--> R
  L[LLM, optional] -.unusual wording.-> R
  L -.rewording, numbers checked.-> W
```

| Module | Job |
|---|---|
| [`router.py`](analyst_agent/router.py) | Turns text into a typed intent: kind, metric, filters, dimension, period. Handles follow-ups and refusals. |
| [`dates.py`](analyst_agent/dates.py) | Resolves "last week", "since Labor Day" or "yestrday" on a 4-5-4 fiscal calendar. |
| [`semantic.py`](analyst_agent/semantic.py) | The only definitions of metrics and dimensions. |
| [`analysis.py`](analyst_agent/analysis.py) | Builds the evidence: totals, breakdowns, driver search, funnel, fulfillment, customers. |
| [`validator.py`](analyst_agent/validator.py) | Reconciles totals and traces numbers in LLM text. |
| [`answer.py`](analyst_agent/answer.py) | Writes the findings, picks the visuals and streams the events. |

## Design decisions

- **User text never becomes SQL.** Queries are templates with bound parameters, and filter values must exist in the catalog.
- **Sales changes decompose exactly.** Sales = orders × units per order × average unit price. Working in logs splits the change across the three with no unexplained remainder.
- **"Why" means comparing, not just ranking.** For a product question, the agent checks neighbouring products, the other channel, promotion mix, site traffic, and holidays or weather that fell in only one of the two years.
- **Last year is the same weekday, 364 days back.** Windows longer than that would overlap themselves, so the agent gives no comparison.
- **LLM text has to earn its place.** If a reworded summary contains a number that isn't in the evidence, the rule-written version is shown instead.
- **It shows its work.** Each answer lists its steps, checks and SQL.

## Evaluation

Run `python -m pytest products/retail-analyst-agent`, or `python products/retail-analyst-agent/eval/run_eval.py` for the routing score alone.

| Check | Result |
|---|---|
| Routing: intent, metric, dates and scope all correct | 49 of 49 questions |
| Out-of-scope or unsafe questions refused | 5 of 5 |
| Answers whose parts add up to the total | every check in the question set |
| Driver answer against separate SQL on the raw tables | sales and orders match, both years |
| Planted causes of the online Small Appliances decline | 3 of 3 named: fewer orders, deeper promotion, weaker email traffic |
| Planted cold snap behind Midwest outerwear growth | named |

**Read the routing score as a regression test, not as accuracy on unseen questions.** I wrote the questions and the parser. The first run scored 45 of 47. I fixed those misses, along with a scope bug found by another test, and added two more questions.

## Limits

- The driver findings are associations. The agent says where a change sits and what moved with it, not what caused it.
- Site traffic has no product detail, so an email decline is reported for the whole site.
- The parser covers English and this catalog. Very different phrasing needs the LLM, or it is refused.
- Number tracing checks that a figure exists in the evidence. It ignores signs and can't tell whether the figure is attached to the right noun.
- Sessions live in memory, so a restart clears them.

## What the production version did differently

It ran on a cloud data warehouse, with an LLM doing more of the routing and writing. It also covered more domains, such as inventory. This version keeps the same shape: route, resolve dates, gather evidence, validate, then write.
