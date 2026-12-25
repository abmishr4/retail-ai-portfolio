"""Two evaluations.

Rules router, every labelled field must match:
    python eval/run_eval.py
Whole answers, on a file of harder questions:
    python eval/run_eval.py --file eval/questions_hard.json --engine rules|gemini [--limit n] [--model m]

A hard question is {id, question, why_hard, decline, needs: [{metric, dimension, filters, period}]}. It passes when it
is declined as expected, or when every need was covered by an analysis with the same metric, dimension, filters and
dates, and every number in the text matches figures the scorer queries again for itself. This checks that the right things were looked up, not that the prose is good.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from analyst_agent import agent, answer
from analyst_agent import analysis as A
from analyst_agent.data import events_in
from analyst_agent.dataset import retailer
from analyst_agent.router import _tidy, parse
from analyst_agent.semantic import METRICS
from analyst_agent.tools import MAX_ROWS, BadCall, read_period
from analyst_agent.validator import untraced
from retail_core import fiscal
from retail_core import formatting as fmt

QUESTIONS = Path(__file__).with_name("questions.json")
FIELDS = ["kind", "metric", "dimension", "filters", "ascending", "rank_by", "top_n"]


def score() -> list[dict]:
    out = []
    for case in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        last = parse(case["after"]) if "after" in case else None
        got = parse(case["q"], last)
        miss = {k: (case[k], getattr(got, k)) for k in FIELDS if k in case and getattr(got, k) != case[k]}
        for k in ("start", "end"):
            have = str(getattr(got.period, k)) if got.period else None
            if k in case and have != case[k]:
                miss[k] = (case[k], have)
        out.append({"q": case["q"], "kind": case["kind"], "miss": miss})
    return out


def _filters(metric: str, dimension: str | None, filters: dict) -> dict:
    """Drop filters that change nothing: traffic, shipments and marketing channels are online by nature."""
    f = _tidy(filters)
    online = (metric in METRICS and METRICS[metric].source != "lines") or "marketing_channel" in {dimension, *f} or (
        f.get("fulfillment_type", "IN_STORE") != "IN_STORE")
    if (online and f.get("channel") == "ONLINE") or (dimension == "store" and f.get("channel") == "STORE"):
        f.pop("channel")
    return f


def covers(need: dict, a: dict) -> bool:
    """Whether the analysis reported the figure that was needed. Besides an exact match, two look-ups hold the same figure:
    a result that also reports the metric for the same scope, and a split by the dimension the need filters on."""
    period, _ = read_period(retailer(), {"period": need.get("period")})
    if (str(period.start), str(period.end)) != (a["start"], a["end"]):
        return False
    metric, dim, filters, split = need["metric"], need.get("dimension"), need.get("filters") or {}, a["dimension"]
    if (metric == a["metric"] and dim in [split, *a["searched"]] or dim is None and split is None and metric in a["beside"]) and (
            _filters(metric, dim, filters) == _filters(metric, dim, a["filters"])):
        return True
    reported = [a["metric"], *(a["beside"] if a["tool"] == "site_traffic" else [])]  # its table has every traffic metric for each channel
    return (metric in reported and dim is None and split in filters and split not in a["filters"]
            and len(retailer().catalog[split]) <= MAX_ROWS  # every value is in the table the model reads
            and _filters(metric, split, {k: v for k, v in filters.items() if k != split}) == _filters(metric, split, a["filters"]))


KINDS = {k: m.kind for k, m in METRICS.items()} | {  # what each result field measures; anything else takes the kind of its parent
    "customers": "count", "new": "count", "returning": "count", "spend": "money", "frequency": "ratio", "allocated": "count",
    "effect": "money", "share": "pct", "concentration": "pct", "rate": "pct", "store_avg": "pct", "swing": "pct", "short": "pct",
    "mix": "money", "sibling": "money", "other_channel": "money", "tiers": "money", "class_movers": "money", "class_offsets": "money"}


def _numbers(x, kind: str, key: str = "") -> list[str]:
    """Every number in an analysis result, written only in the unit it is measured in. Changes carry their sign."""
    if isinstance(x, dict):
        return [s for k, v in x.items() for s in _numbers(v, KINDS.get(k, kind), k)]
    if isinstance(x, list | tuple):
        return [s for v in x for s in _numbers(v, kind, key)]
    if isinstance(x, bool | str) or x is None or x != x:
        return []
    v, a, sign = float(x), abs(float(x)), "-" if x < 0 else "+"
    if key in ("yoy", "change"):
        return [fmt.change(v), fmt.change(v, 2), f"{v * 100:+.6f}%"]
    if key == "short":  # units at one store; the overall short-pick rate is a nested dict
        kind = "count"
    signed = key in ("diff", "effect")
    lead, w = (sign, a) if signed else ("", v)
    if kind in ("money", "ratio_money"):
        return [f"{lead}{fmt.money(w)}", f"{lead}${w:.0f}", f"{lead}${w:.6f}"]
    if kind == "count":
        return [f"{lead}{fmt.count(w)}", f"{lead}{w:.6f}"]
    if kind == "pct":
        return [fmt.bps(v)] if signed else [fmt.pct(v), fmt.pct(v, 2), f"{v * 100:.6f}%"]
    return [f"{lead}{w:.2f}", f"{lead}{w:.6f}"]


def evidence(a: dict) -> str:
    """The numbers behind one analysis, queried again from the data. Nothing here comes from the answer being scored."""
    p, m, tool, f = fiscal.make("", date.fromisoformat(a["start"]), date.fromisoformat(a["end"])), a["metric"], a["tool"], a["filters"]
    if m == "events":
        now, before = events_in(p.start, p.end), events_in(p.ly_start, p.ly_end)
        return json.dumps([len(now), len(before), now, before])
    out = [" ".join(str(d.year) for d in (p.start, p.end, p.ly_start, p.ly_end))]  # "Black Friday 2026"
    source = METRICS[m].source if m in METRICS else None
    kind = METRICS[m].kind if m in METRICS else "money"

    def add(x, k: str = kind) -> None:
        out.extend(_numbers(x, k))

    if m == "customers":
        add(A.customers(f, p))
    elif tool == "explain_change":
        d = A.find_drivers(f, p)
        add(d, "money")
        return "\n".join([*out, json.dumps(d["events"])])
    elif tool == "fulfillment" or source == "shipments":
        d = A.fulfillment(f, p)
        add(d, "money")
        add(sum(s["rate"] > 2 * (d["store_avg"] or 0) for s in d["stores"]), "count")
    elif source == "traffic":
        add(A.funnel(p, f.get("marketing_channel")))
    else:
        t = A.totals(f, p)
        add([t, A.comp_tree(t["metrics"])])
    if tool == "get_trend":
        s = A.shape(m, f, p)
        add([A.totals(f, p, [m]), A.daily(m, f, p), s])
        if s:
            add([{"diff": s["last"]["ty"] - s["first"]["ty"]}, {"diff": s["biggest"]["to"] - s["biggest"]["from"]}])
            add(len(s["weeks"]), "count")
    if tool == "break_down":
        rows = [r for r in A.breakdown(m, a["dimension"], f, p)["rows"]
                if a["dimension"] != "store" or (r["ty"] or METRICS[m].kind == "pct") and r["member"] != "DC / vendor"]
        yoy = [r["yoy"] or 0 for r in rows]
        add(rows)
        add([len(rows), sum(r["diff"] is not None for r in rows), sum(y > 0.005 for y in yoy), sum(y < -0.005 for y in yoy)], "count")
    return "\n".join(out)


def _prose(events: list[dict]) -> str:
    """Everything the visitor reads as a sentence."""
    out = []
    for e in events:
        if e["type"] == "narrative":
            out += [e["headline"], *e.get("next", []), *e.get("notes", []), *(f"{x['title']}\n{x['text']}" for x in e.get("findings", []))]
        elif e["type"] == "message":
            out.append(e.get("text", ""))
    return "\n".join(out)


def judge(case: dict, events: list[dict], engine: str) -> list[str]:
    """Reasons the question failed; empty means it passed."""
    done = events[-1]
    why = [f"fell back to rules: {done['fallback']}"] if engine == "gemini" and done.get("fallback") else []
    prose = _prose(events)
    bad = untraced(prose, "\n".join(evidence(a) for a in done["analyses"])) if prose else ()
    if bad:
        why.append(f"unsupported numbers: {', '.join(sorted(bad))}")
    declined = any(e.get("refused") for e in events)
    if case["decline"] or declined:
        return why + ([] if case["decline"] == declined else ["declined" if declined else "should have declined"])
    for need in case["needs"]:
        try:
            if not any(covers(need, a) for a in done["analyses"]):
                why.append(f"not looked up: {json.dumps(need)}")
        except BadCall as e:
            why.append(f"question file: {e}")
    why += [f"check failed: {c['label']}" for e in events if e["type"] == "evidence" for c in e["checks"] if not c["ok"]]
    return why


def ask(case: dict, engine: str, model: str | None) -> dict:
    t0 = time.monotonic()
    try:
        events = list(answer.run(case["question"]) if engine == "rules" else agent.run(case["question"], ip=f"eval-{case['id']}", model=model))
        why = judge(case, events, engine)
    except Exception as e:
        events, why = [{"type": "done", "cost_usd": 0.0, "turns": 0, "analyses": []}], [f"crashed: {type(e).__name__}: {e}"]
    done = events[-1]
    text = next((e.get("headline") or e.get("text") for e in events if e["type"] in ("narrative", "message")), "")
    return {"id": case["id"], "question": case["question"], "passed": not why, "why": why, "answer": text, "cost_usd": done["cost_usd"],
            "seconds": round(time.monotonic() - t0, 2), "turns": done["turns"], "analyses": done["analyses"]}


def _paced(chat, per_minute: int):
    """The same call, never sooner than the limit allows."""
    last = [0.0]

    def call(*args, **kw):
        time.sleep(max(0.0, last[0] + 60 / per_minute - time.monotonic()))
        last[0] = time.monotonic()
        return chat(*args, **kw)
    return call


def evaluate(file: Path, engine: str, limit: int | None = None, model: str | None = None, workers: int = 8) -> dict:
    cases = json.loads(file.read_text(encoding="utf-8"))[:limit]
    retailer()  # build the tables once, before the threads start
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda c: ask(c, engine, model), cases))
    n = max(len(rows), 1)
    cost, secs = [r["cost_usd"] for r in rows], [r["seconds"] for r in rows]
    return {"engine": engine, "model": (model or agent.llm.MODEL) if engine == "gemini" else None, "questions": len(rows),
            "passed": sum(r["passed"] for r in rows), "pass_rate": sum(r["passed"] for r in rows) / n,
            "cost_avg": sum(cost) / n, "cost_max": max(cost, default=0), "cost_total": sum(cost),
            "seconds_avg": sum(secs) / n, "seconds_max": max(secs, default=0), "results": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path)
    ap.add_argument("--engine", choices=["rules", "gemini"], default="rules")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model")
    ap.add_argument("--per-minute", type=int, help="model calls a minute, one question at a time; a free key allows 15")
    o = ap.parse_args()
    if not o.file:
        res = score()
        for r in res:
            if r["miss"]:
                print("MISS", r["q"], r["miss"])
        ok = sum(not r["miss"] for r in res)
        print(f"{ok} of {len(res)} questions fully correct ({ok / len(res):.0%})")
        return
    if o.engine == "gemini" and not agent.llm.available():
        raise SystemExit("Gemini is not configured, so there is nothing to score.")
    if o.per_minute:
        agent.llm.chat = _paced(agent.llm.chat, o.per_minute)
    out = evaluate(o.file, o.engine, o.limit, o.model, 1 if o.per_minute else 8)
    for r in out["results"]:
        if not r["passed"]:
            print(f"FAIL {r['id']} {r['question']}\n     " + "\n     ".join(r["why"]))
    print(f"{out['passed']} of {out['questions']} passed ({out['pass_rate']:.0%}), engine {o.engine} {out['model'] or ''}")
    print(f"cost: average ${out['cost_avg']:.4f}, maximum ${out['cost_max']:.4f}, total ${out['cost_total']:.4f}")
    print(f"time: average {out['seconds_avg']:.1f} s, maximum {out['seconds_max']:.1f} s")
    target = o.file.with_name(f"{o.file.stem}_results_{o.engine}.json")
    target.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
