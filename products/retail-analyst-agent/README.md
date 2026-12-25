# Retail Analyst Agent

Ask a business question in plain English and get the number, what drove it, and the queries behind it.

This is a public, simplified rebuild of a conversational analytics system I built for merchants and executives. The code is new, and the retailer and its data are synthetic.

![Answer to "Why is online Small Appliances down over the last 6 weeks?"](docs/driver-answer.png)

## The problem

Business users ask "why is this down?", and the answer usually means an analyst slicing the data by hand. An LLM connected straight to a warehouse is fast, but it can pick the wrong dates, invent a join or misquote a number, and nobody can tell from the reply.

Here Gemini plans the analysis and writes the answer, but it only works through a small set of tools. Governed SQL produces every number, and each figure the model writes is checked against those results. If the model is off, over budget, slow or wrong twice, the visitor gets an answer written by rules from the same evidence.

## How it works

```mermaid
flowchart LR
  Q[Question] --> S{Saved answer?}
  S -->|yes| U[Streamed answer<br/>steps, tiles, charts, table, SQL]
  S -->|no| G[Gemini<br/>at most 4 look-up turns, 40 s]
  G <-->|tool calls| T[Tools<br/>arguments checked]
  T --> A[Analysis<br/>fixed, parameterized SQL]
  G -->|finish| V[Number check<br/>one chance to correct]
  G -->|decline| U
  V --> U
  G -.off, over budget, slow, failed.-> R[Rules router and writer]
  V -.wrong twice.-> R
  R --> A
  R --> U
```

| Module | Job |
|---|---|
| [`agent.py`](analyst_agent/agent.py) | The loop: prompt, turns, time limit, cost, number check, fallback. |
| [`tools.py`](analyst_agent/tools.py) | The eight look-ups the model may call. Checks arguments and returns short, formatted results. |
| [`dataset.py`](analyst_agent/dataset.py) | What the agent may talk about. A second dataset would be another object like this one. |
| [`analysis.py`](analyst_agent/analysis.py) | Builds the evidence: totals, breakdowns, trend shape, driver search, traffic, fulfillment, customers. |
| [`semantic.py`](analyst_agent/semantic.py), [`dates.py`](analyst_agent/dates.py) | The only definitions of metrics and dimensions, and of phrases such as "since Labor Day" on a 4-5-4 calendar. |
| [`router.py`](analyst_agent/router.py), [`answer.py`](analyst_agent/answer.py) | The rules path: turns text into a typed intent, writes findings, builds charts and tables. |
| [`validator.py`](analyst_agent/validator.py) | Reconciles totals and traces numbers in model text. |
| [`saved_answers.py`](analyst_agent/saved_answers.py) | Replays saved answers to the starter questions while the data is unchanged. |

## Design decisions

- **Neither visitor nor model text becomes SQL.** Queries are templates with bound parameters. Metrics, dimensions and filter values must exist in the catalog. A bad tool call gets an explanation, not a query.
- **The model cannot draw a number.** It names which results to show, and code builds the charts and tables from them.
- **Figures must trace, with their direction.** Rounding is allowed, but only to fewer digits and in the same unit. "Down 12.4%" needs -12.4% in the results, and "up" needs a positive one. A bare "12.4%" may match either. Dates and spans such as "6 weeks" are not treated as figures.
- **The limits are hard.** The model gets five calls: four that may look things up and one that may only finish or decline. A correction has to fit inside them, and an answer that arrives after 40 seconds is dropped.
- **A call that would answer something else is refused.** Asking for short picks on store purchases, or giving a start date with no end, gets an explanation instead of a near match.
- **Failure is quiet for the visitor and recorded for me.** The last event of every answer says which engine wrote it, the cost, the turns, what was looked up and why the rules took over. The page footer names the engine.
- **Text from outside is data.** The prompt says so, and the real protection is that the tools can only read governed metrics.
- **Sales changes decompose exactly.** Sales = orders × units per order × average unit price. Working in logs splits the change across the three with no unexplained remainder.
- **A trend is a shape.** The answer gives the first and last full week and whether the move is speeding up or easing, then the year-on-year figure. If the latest week disagrees with the pattern, it makes no claim about pace.
- **Last year is the same weekday, 364 days back.** Windows longer than that would overlap themselves, so the agent gives no comparison.

## Running it

With no settings, rules answer everything. To use Gemini, set `GOOGLE_CLOUD_PROJECT` or `GEMINI_API_KEY`.

```
python -m analyst_agent.save_answers                       # write the saved starter answers
python eval/run_eval.py                                    # rules routing score
python eval/run_eval.py --file eval/questions_hard.json --engine gemini --limit 10
python eval/run_eval.py --file eval/questions_new.json --engine gemini
```

The hard-question run asks eight questions at a time. A question passes when it is declined as expected, or when every analysis it needs was run with the right metric, scope and dates, and every number in the text matches figures the scorer queries again for itself. That measures whether the right things were looked up, not how well the answer reads.

## Evaluation

| Check | Result |
|---|---|
| Gemini on 20 new questions, first look | **16, 15 and 16 of 20 in three runs (78%)** |
| The same 20 after fixing what that run showed | 19, 19 and 18 of 20 (93%) |
| Gemini on the 40 hard questions, after fixes | 35, 38 and 35 of 40 (90%); 28 of 40 at first |
| The same 40 after a stricter check on which row a figure belongs to | 32, 32 and 33 of 40 (81%). Seven of the 23 misses were Google server errors, where the rules answered instead |
| Cost and time per question | $0.003 on average and $0.007 at most; usually 3 to 5 seconds |
| Rules on the same 40 hard questions | 16 of 40, and 8 of those are correct refusals. Three refusal rules were added after seeing the set. On the 20 new ones: 4, all refusals. |
| Rules routing: intent, metric, dates and scope all correct | 49 of 49 questions |
| Out-of-scope or unsafe questions refused by the rules | 5 of 5 |
| Rules answers whose parts add up to the total | every check in the question set |
| Driver answer against separate SQL on the raw tables | sales and orders match, both years |
| Planted causes of the online Small Appliances decline | 3 of 3 named by the rules: fewer orders, deeper promotion, weaker email traffic |
| Planted cold snap behind Midwest outerwear growth | named by the rules |

**The 78% is the number to trust.** Those 20 questions were written by a different Gemini model and checked by hand before any run. I had not tuned for them. The higher scores came after I fixed what the misses showed. The model is `gemini-3.5-flash-lite`, and its answers vary a little from run to run.

What the misses led to:

- **A dropped scope.** The model once wrote the department beside the filters instead of inside them. The tool ignored it, so company sales were reported as Outerwear sales with every check green. Tools now correct or refuse any argument they do not recognise.
- **A check that was too strict.** The wrong-metric check rejected many correct sentences and, in 80 logged runs, no real swap. It now rejects only clear mismatches.
- **Splits that did not add up.** Marketing channel and loyalty tier left out store orders and guests. This was in the rules code too.
- **Fairer scoring.** The scorer first wanted one exact look-up. It now also accepts another one that reports the same figure, and two labels were corrected. Part of the gain from 28 comes from this.

Still missed most of the time: a request for ship-from-store orders in unusual words, and "socks" read as the department instead of the class.

The agent loop is tested with a scripted model: invalid arguments, an invented number once and twice, a reversed sign, the call limit, an answer that arrives late, the budget, declining, and injected text. Those tests prove the guard rails, not the quality of Gemini's answers.

**Read the routing score as a regression test, not as accuracy on unseen questions.** I wrote the questions and the parser. The first run scored 45 of 47. I fixed those misses, along with a scope bug found by another test, and added two more questions. The label for the email trend question later changed from traffic to trend, when trend answers were rewritten.

## Limits

- The driver findings are associations. The agent says where a change sits and what moved with it, not what caused it.
- Site traffic has no product detail, so an email decline is reported for the whole site.
- Number tracing checks that a figure exists in the results. It does not read numbers written as words, and checks that the right metric is named in the same sentence, but not that it belongs to the right product, place or week. Direction is read from a list of common words close to the number, so an unusual phrasing counts as no direction.
- Trend shapes are not adjusted for season. A rise into Thanksgiving reads as a rise, which is why the comparison with last year sits beside it.
- When the rules take over, their reading of an unusual question can be narrower than the model's, or a refusal.
- Sessions and spending limits live in memory, so a restart clears them.

## What the production version did differently

It ran on a cloud data warehouse and covered more domains, such as inventory. This version keeps the same shape: plan, resolve dates, gather evidence, validate, then write.
