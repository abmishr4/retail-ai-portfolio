"""The tools the model may call: thin, validated wrappers over the rules-built evidence.

Arguments are checked against the dataset's metrics, dimensions and values before anything runs,
so model or visitor text never reaches SQL. A bad call returns an explanation the model can act on.
Results are short, already formatted, and carry a record of what was looked at.
"""
from __future__ import annotations

import difflib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from retail_core import fiscal

from . import dates
from .answer import Answer, delta_text, f, record, sentence_noun
from .data import events_in
from .dataset import Dataset
from .router import Intent, _tidy
from .semantic import DIM_LABELS, METRICS

MAX_ROWS = 12
ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


class BadCall(ValueError):
    """The model asked for something that does not exist. The message is written for the model."""


@dataclass
class Result:
    data: dict       # what the model reads
    analysis: dict   # what was looked at: tool, metric, dimension, filters, dates
    step: str        # the same in plain words, for the visitor
    answer: Answer   # charts, tables, checks and SQL, all built by code


# ---------------------------------------------------------------- arguments
def _pick(kind: str, value, allowed) -> str:
    if value in allowed:
        return value
    raise BadCall(f"Unknown {kind} '{str(value)[:60]}'. Use one of: {', '.join(allowed)}.")


def read_filters(ds: Dataset, raw) -> dict[str, str]:
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise BadCall('filters must be an object such as {"region": "Midwest"}.')
    out = {}
    for dim, value in raw.items():
        if value in (None, ""):
            continue
        _pick("filter", dim, list(ds.catalog))
        known = {v.casefold(): v for v in ds.catalog[dim]}
        hit = known.get(str(value).strip().casefold())
        if hit is None:
            elsewhere = [d for d, vals in ds.catalog.items() if str(value).casefold() in (v.casefold() for v in vals)]
            near = difflib.get_close_matches(str(value).casefold(), known, n=4, cutoff=0.5)
            hint = (f"It is a {elsewhere[0]}, so filter on {elsewhere[0]}." if elsewhere else
                    f"Closest values: {', '.join(known[n] for n in near)}." if near else
                    f"Values include: {', '.join(ds.catalog[dim][:10])}.")
            raise BadCall(f"'{str(value)[:60]}' is not a {dim}. {hint}")
        out[dim] = hit
    return _tidy(out)


def read_period(ds: Dataset, args: dict) -> tuple[fiscal.Period, list[str]]:
    """Explicit dates win; otherwise a phrase; otherwise the latest complete week."""
    phrase = str(args.get("period") or "").strip()[:80]
    given = [k for k in ("start", "end") if args.get(k)]
    days = [str(args[k]) for k in given] or ISO.findall(phrase)
    if len(given) == 1:
        raise BadCall(f"{'end' if given == ['start'] else 'start'} is missing. Give both start and end. Data runs to {ds.as_of}.")
    if len(days) == 1 and not re.fullmatch(rf"(?:on\s+)?{ISO.pattern}", phrase, re.I):  # "since 2026-10-01" is not one day
        raise BadCall(f"'{phrase}' names one date. Give both start and end. Data runs to {ds.as_of}.")
    if days:
        try:
            start, end = date.fromisoformat(days[0]), date.fromisoformat(days[-1])
        except ValueError:
            raise BadCall("start and end must be dates written YYYY-MM-DD.") from None
        if not ds.first_day <= start <= end <= ds.as_of:
            raise BadCall(f"Dates must run from start to end inside {ds.first_day} to {ds.as_of}.")
        label = (f"{start:%a %b} {start.day}, {start.year}" if start == end else
                 f"From {start:%b} {start.day}{'' if start.year == end.year else f', {start.year}'} to {end:%b} {end.day}, {end.year}")
        return fiscal.make(label, start, end), []
    m = dates.resolve(phrase)
    if phrase and m.phrase is None:
        raise BadCall(f"Could not read the period '{phrase}'. Use a phrase such as 'last 6 weeks', 'last month', 'october', "
                      "'q3', 'year to date' or 'black friday', or give start and end dates.")
    return m.period, [m.note] if m.note else []


def _intent(ds: Dataset, kind: str, args: dict, metric: str = "sales", dimension: str | None = None, filters: dict | None = None) -> Intent:
    period, notes = read_period(ds, args)
    filters = read_filters(ds, args.get("filters")) if filters is None else filters
    source = ds.metrics[metric].source
    if source == "shipments" or kind == "fulfillment":
        store = next((f"{k}={v}" for k, v in filters.items() if (k, v) in {("channel", "STORE"), ("fulfillment_type", "IN_STORE")}), None)
        if store:
            raise BadCall(f"{store} does not fit here: fulfillment and short picks are measured on online orders only. Drop that filter, "
                          "or use a sales metric for store purchases.")
    if source != "lines" and filters.get("channel") == "ONLINE":  # these are online already
        filters.pop("channel")
    if source == "traffic" and (set(filters) | {dimension or "marketing_channel"}) - {"marketing_channel"}:
        raise BadCall(f"{metric} is measured for the whole website, so it can only be split or filtered by marketing_channel. "
                      "For products, places or stores use an order metric such as sales or orders.")
    return Intent(kind, period, metric, filters, dimension, notes=notes)


# ---------------------------------------------------------------- tools
def get_totals(ds: Dataset, args: dict) -> Answer:
    metric = _pick("metric", args.get("metric"), list(ds.metrics))
    kind = {"lines": "kpi", "traffic": "funnel", "shipments": "fulfillment"}[ds.metrics[metric].source]
    return _build(_intent(ds, kind, args, metric))


def break_down(ds: Dataset, args: dict) -> Answer:
    metric = _pick("metric", args.get("metric"), list(ds.metrics))
    i = _intent(ds, "breakdown", args, metric, _pick("dimension", args.get("dimension"), ds.dimensions))
    i.rank_by = "change" if args.get("rank_by") == "change" else "value"
    i.ascending = args.get("lowest_first") is True
    i.top_n = MAX_ROWS
    return _build(i)


def get_trend(ds: Dataset, args: dict) -> Answer:
    return _build(_intent(ds, "trend", args, _pick("metric", args.get("metric"), list(ds.metrics))))


def explain_change(ds: Dataset, args: dict) -> Answer:
    return _build(_intent(ds, "driver", args))


def site_traffic(ds: Dataset, args: dict) -> Answer:
    traffic = [k for k, m in ds.metrics.items() if m.source == "traffic"]
    channel = args.get("marketing_channel")
    filters = read_filters(ds, {"marketing_channel": channel} if channel else {})
    return _build(_intent(ds, "funnel", args, _pick("metric", args.get("metric") or "visits", traffic), filters=filters))


def fulfillment(ds: Dataset, args: dict) -> Answer:
    view = _pick("view", args.get("view"), ["mix", "short_picks"])
    return _build(_intent(ds, "fulfillment", args, "short_pick_rate" if view == "short_picks" else "sales"))


def customers(ds: Dataset, args: dict) -> Answer:
    return _build(_intent(ds, "customer", args))


def events(ds: Dataset, args: dict) -> Answer:
    a = Answer(_intent(ds, "events", args, filters={}))
    p = a.p
    rows = [{"year": year, "name": e["name"], "dates": f"{e['start']} to {e['end']}", "about": e["description"]}
            for year, first, last in (("This year", p.start, p.end), ("Last year", p.ly_start, p.ly_end)) for e in events_in(first, last)]
    now = sum(r["year"] == "This year" for r in rows)
    a.headline = f"{now} events fell in this period and {len(rows) - now} in the same period last year."
    a.tables.append({"title": "Holidays, weather and seasonal events", "rows": rows, "columns": [
        {"key": "year", "label": "Year"}, {"key": "name", "label": "Event"}, {"key": "dates", "label": "Dates"}, {"key": "about", "label": "What it is"}]})
    return a


def _build(i: Intent) -> Answer:
    a = Answer(i)
    getattr(a, i.kind)()
    if not a.found:
        raise BadCall(f"{a.headline} Widen the period, drop a filter, or tell the visitor the data does not cover this.")
    return a


# ------------------------------------------------------------ what the model reads
def compact(a: Answer) -> dict:
    p = a.p
    out = {"summary": a.headline, "scope": a.scope,
           "dates": f"{p.start} to {p.end} ({p.label}); last year {p.ly_start} to {p.ly_end}",
           "findings": [f"{x['title']}: {x['text']}" for x in a.findings]}
    if a.tiles:
        out["figures"] = [" | ".join(str(t[k]) for k in ("label", "value", "delta", "sub") if t.get(k)) for t in a.tiles + a.more]
    if a.weeks:
        m = a.i.metric
        out["weeks"] = [{"week_of": w["week"], "value": f(m, w["ty"]), "last_year": f(m, w["ly"]), "change": delta_text(m, w) or "n/a"}
                        for w in a.weeks[-MAX_ROWS:]]
        out["full_weeks_in_period"] = len(a.weeks)
    for t in a.tables:
        rows = [{c["label"]: r[c["key"]] for c in t["columns"]} | ({"Change in dollars": r["amount"]} if "amount" in r else {}) for r in t["rows"]]
        out[t["title"]] = rows[:MAX_ROWS]
        if len(rows) > MAX_ROWS:
            out[f"{t['title']}: rows not shown"] = len(rows) - MAX_ROWS
    if a.movers:
        out["largest dollar changes in each dimension"] = a.movers
    if a.i.notes:
        out["notes"] = a.i.notes
    return out


def labelled(a: Answer) -> list[tuple[str, str | None]]:
    """Each piece of a result with the metric it measures, or None where its own wording says so."""
    by_label = {m.label: k for k, m in METRICS.items()}
    main = a.i.metric if a.i.metric in METRICS else None
    out = [(a.headline, None), *((f"{x['title']}: {x['text']}", None) for x in a.findings), *((str(n), None) for n in a.i.notes)]
    out += [(" | ".join(str(t[k]) for k in ("value", "delta", "sub") if t.get(k)), by_label.get(t["label"]) or "other") for t in a.tiles + a.more]
    out += [(f"{f(main, w['ty'])} | {f(main, w['ly'])} | {delta_text(main, w)}", main) for w in a.weeks or []]
    for t in a.tables:
        for row in t["rows"]:
            for c in t["columns"]:
                name = c["label"].removesuffix(" vs LY")
                metric = by_label.get(name) or (main if name in ("This year", "Last year", "Change") else None)
                out.append((str(row[c["key"]]), metric))
            if "amount" in row:
                out.append((str(row["amount"]), main))
    out += [(json.dumps(a.movers, ensure_ascii=False), "sales")] if a.movers else []
    return out


# Only rows with a proper name can be checked. "Regular price" is also "full-price", and a "Member" a "standard member".
NAMED = {"division", "department", "class", "brand", "region", "dma", "store", "marketing_channel"}


def owned(a: Answer) -> list[tuple[str, frozenset]]:
    """Each piece of a result with the row it belongs to, such as Jackets. An empty set means it describes the whole scope."""
    named = {DIM_LABELS[d] for d in NAMED}
    out = [(str(v), frozenset([str(row["member"])] if t["columns"][0]["label"] in named else []))
           for t in a.tables for row in t["rows"] if "member" in row for k, v in row.items() if k != "member"]
    for label, rows in (a.movers or {}).items():
        for line in rows:
            if m := re.match(r"(.+?) ([-+−]\$.*)", line):
                out.append((m[2], frozenset([m[1]] if label in named else [])))
    out = [(s, frozenset(n for n in who if not n.startswith("Unknown"))) for s, who in out]   # "Unknown (guests)" goes by many names
    names = {n.casefold() for _, who in out for n in who}
    whole = [a.headline, *(f"{x['title']}: {x['text']}" for x in a.findings), *map(str, a.i.notes)]
    out += [(s, frozenset()) for s in whole if not any(n in s.casefold() for n in names)]
    out += [(str(t[k]), frozenset()) for t in a.tiles + a.more for k in ("value", "delta", "sub") if t.get(k)]
    main = a.i.metric if a.i.metric in METRICS else None
    return out + [(f"{f(main, w['ty'])} | {f(main, w['ly'])} | {delta_text(main, w)}", frozenset()) for w in a.weeks or []]


def scoped(answers: list[Answer]) -> list[tuple[str, frozenset]]:
    """For a comparison of scopes: each whole-scope piece with what sets its scope apart, such as Midwest against South."""
    shared = set.intersection(*(set(a.i.filters.items()) for a in answers)) if answers else set()
    out = []
    for a in answers:
        apart = set(a.i.filters.items()) - shared
        own = frozenset(v for d, v in apart) if all(d in NAMED for d, _ in apart) else frozenset()
        out += [(s, own if not who else frozenset()) for s, who in owned(a)]
    return out


# ------------------------------------------------------------------ registry
@dataclass(frozen=True)
class Tool:
    run: Callable[[Dataset, dict], Answer]
    about: str
    takes: tuple[str, ...]
    needs: tuple[str, ...]
    step: Callable[[Intent], str]


WHEN = ("period", "start", "end")
TOOLS = {
    "get_totals": Tool(get_totals, "One metric for a scope and period against last year, with the related headline metrics.",
                       ("metric", "filters", *WHEN), ("metric",), lambda i: f"Checked {sentence_noun(i.metric)}"),
    "break_down": Tool(break_down, "One metric split by one dimension, ranked by value or by change from last year. Up to 12 rows.",
                       ("metric", "dimension", "filters", "rank_by", "lowest_first", *WHEN), ("metric", "dimension"),
                       lambda i: f"Checked {sentence_noun(i.metric)} by {DIM_LABELS[i.dimension].lower()}"),
    "get_trend": Tool(get_trend, "How one metric moved week by week: first and last week, direction, whether the move is speeding up or easing, "
                      "the biggest weekly move, and the same against last year.",
                      ("metric", "filters", *WHEN), ("metric",), lambda i: f"Followed {sentence_noun(i.metric)} week by week"),
    "explain_change": Tool(explain_change, "Why sales changed from last year: splits the change into orders, units per order and price, then searches products, "
                           "channel, region, price type and marketing channel, neighbouring products, site traffic and events. Start here for any 'why'.",
                           ("filters", *WHEN), (), lambda i: "Looked for what drove the sales change"),
    "site_traffic": Tool(site_traffic, "Website visits, conversion and revenue per visit, in total and by marketing channel.",
                         ("traffic_metric", "marketing_channel", *WHEN), (), lambda i: "Checked website traffic"),
    "fulfillment": Tool(fulfillment, "Online orders: view 'mix' gives sales by fulfillment type, view 'short_picks' gives short-pick rate by store. Covers ship-from-store and pickup orders together "
                        "unless you filter fulfillment_type.",
                        ("view", "filters", *WHEN), ("view",), lambda i: "Checked how online orders were fulfilled"),
    "customers": Tool(customers, "Identified customers in aggregate: active, new, returning, spend, order frequency and loyalty tier.",
                      ("filters", *WHEN), (), lambda i: "Checked customer counts"),
    "events": Tool(events, "Holidays, weather and seasonal events in a period and in the same period last year.", WHEN, (), lambda i: "Checked the calendar"),
}


def _known(ds: Dataset, tool: Tool, args: dict) -> dict:
    """Nothing the model asks for may be dropped in silence: an ignored scope would return the wrong total under the right name."""
    takes = {"metric" if k == "traffic_metric" else k for k in tool.takes}
    extra = {k: v for k, v in args.items() if k not in takes and v not in (None, "", {}, [])}
    if not extra:
        return args
    if "filters" in takes and set(extra) <= set(ds.catalog) and isinstance(args.get("filters") or {}, dict):  # a filter written one level too high
        inside = args.get("filters") or {}
        if not any(k in inside and inside[k] != v for k, v in extra.items()):
            return {k: v for k, v in args.items() if k in takes} | {"filters": {**inside, **extra}}
    raise BadCall(f"This tool does not take {', '.join(sorted(map(str, extra)))[:120]}. It takes: {', '.join(sorted(takes))}."
                  + (" Put products, places and channels inside filters." if "filters" in takes else ""))


def call(ds: Dataset, name: str, args: dict | None) -> Result:
    """Run one tool. Raises BadCall with a message for the model."""
    tool = TOOLS[_pick("tool", name, ds.tools)]
    a = tool.run(ds, _known(ds, tool, dict(args or {})))
    if a.i.kind == "events":
        looked = {"tool": name, "metric": "events", "dimension": None, "filters": {}, "searched": [], "beside": [], "start": str(a.p.start), "end": str(a.p.end)}
    else:
        looked = record(a.i, a.searched, tool=name, tiles=a.tiles + a.more)
    return Result(compact(a), looked, tool.step(a.i), a)


def declarations(ds: Dataset, closing: bool = False) -> list:
    """What the model is offered. On the last turn it can only finish or decline."""
    from google.genai import types

    text = {"type": "STRING"}

    def words(about, **more):
        return {**text, "description": about, **more}

    params = {
        "metric": words("The metric.", enum=list(ds.metrics)),
        "traffic_metric": words("Which one matters most for the question.", enum=[k for k, m in ds.metrics.items() if m.source == "traffic"]),
        "dimension": words("What to split by.", enum=ds.dimensions),
        "filters": {"type": "OBJECT", "description": "Narrow the scope. Use exact values from the list you were given.",
                    "properties": {d: text for d in ds.catalog}},
        "marketing_channel": words("Only this marketing channel.", enum=ds.catalog.get("marketing_channel")),
        "view": words("What to look at.", enum=["mix", "short_picks"]),
        "rank_by": words("Rank by size or by change from last year.", enum=["value", "change"]),
        "lowest_first": {"type": "BOOLEAN", "description": "True for worst, lowest or biggest decline."},
        "period": words("A phrase such as 'last 6 weeks', 'last month', 'october', 'q3', 'year to date', 'since labor day'."),
        "start": words("First day, YYYY-MM-DD, instead of a phrase."), "end": words("Last day, YYYY-MM-DD."),
    }
    out = [] if closing else [
        {"name": n, "description": TOOLS[n].about, "parameters": {
            "type": "OBJECT", "required": list(TOOLS[n].needs),
            "properties": {("metric" if k == "traffic_metric" else k): params[k] for k in TOOLS[n].takes}}} for n in ds.tools]
    out.append({"name": "finish", "description": "Give the final answer, once the results support it.", "parameters": {
        "type": "OBJECT", "required": ["headline", "findings", "show"], "properties": {
            "headline": words("One or two sentences that answer the question, with the main figure."),
            "findings": {"type": "ARRAY", "description": "Two to four supporting points.", "items": {
                "type": "OBJECT", "required": ["title", "text", "tone"], "properties": {
                    "title": words("Up to six words."), "text": words("One or two sentences."),
                    "tone": words("Good, bad or neutral for the business.", enum=["pos", "neg", "neutral"])}}},
            "next_steps": {"type": "ARRAY", "description": "Up to three things to check next. Leave empty if there is nothing useful.", "items": text},
            "show": {"type": "ARRAY", "description": "Ids of the one or two results whose charts best support the answer, such as r1.", "items": text}}}})
    out.append({"name": "decline", "description": "Say the data cannot answer this question, and why.", "parameters": {
        "type": "OBJECT", "required": ["reason"], "properties": {"reason": words("One or two plain sentences for the visitor.")}}})
    return [types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in out])]
