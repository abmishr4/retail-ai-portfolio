"""Answer a question by rules, as a stream of UI events.

Flow: route -> gather evidence -> reconcile -> write -> plan visuals. No model
is involved. The model agent reuses `Answer` for its evidence, charts and
tables, and `run` is what visitors get when that agent cannot answer.
"""
from __future__ import annotations

import time
from collections.abc import Iterator

from retail_core import formatting as fmt

from . import analysis as A
from .router import Intent, parse
from .semantic import DIM_LABELS, METRICS, describe_scope, scope_phrase
from .validator import reconcile

NEUTRAL = {"promo_share", "clearance_share", "short_pick_rate", "aur", "upt"}
LABELS = {"ONLINE": "Online", "STORE": "Stores", "REGULAR": "Regular price", "PROMO": "Promo", "CLEARANCE": "Clearance",
          "SHIP_TO_HOME": "Ship to home", "BOPIS": "Store pickup", "SHIP_FROM_STORE": "Ship from store",
          "DROP_SHIP": "Drop ship", "IN_STORE": "In store", "Unknown": "Unknown (guests)"}
STARTERS = [
    "Why is online Small Appliances down over the last 6 weeks?",
    "How were sales last week?",
    "Which classes grew the most in the last 4 weeks?",
    "How is email traffic trending over the last 6 weeks?",
    "Short-pick rate by store, last 8 weeks",
    "Why is Outerwear up in the Midwest over the last 4 weeks?",
]


def nice(v) -> str:
    return LABELS.get(v, str(v))


def f(metric: str, v) -> str:
    return METRICS[metric].format(v)


def signed_money(x) -> str:
    if abs(x) < 1000:  # cents are noise in a change
        return f"{'-' if x <= -0.5 else '+' if x >= 0.5 else ''}${abs(x):,.0f}"
    return ("+" if x > 0 else "") + fmt.money(x)


def when(p) -> str:
    """Period label as it reads mid-sentence: 'over the last 6 fiscal weeks', 'in October (FY2026)'."""
    if p.label.startswith("Last "):
        return "over the l" + p.label[1:]
    if p.label.startswith("Fiscal "):
        return "in f" + p.label[1:]
    if p.label.startswith(("Since ", "From ")):
        return p.label[0].lower() + p.label[1:]
    return f"{'on' if p.days == 1 else 'in'} {p.label}"


def delta_text(metric: str, r: dict) -> str | None:
    if r.get("ly") is None:
        return None
    if METRICS[metric].kind == "pct":
        return fmt.bps(r["diff"]) if r["diff"] is not None else None
    return fmt.change(r["yoy"]) if r["yoy"] is not None else None


def tile(metric: str, r: dict, label: str | None = None) -> dict:
    d = delta_text(metric, r)
    cls = "" if metric in NEUTRAL or d is None else ("pos" if (r["diff"] or 0) >= 0 else "neg")
    return {"label": label or METRICS[metric].label, "value": f(metric, r["ty"]), "delta": f"{d} vs LY" if d else None,
            "deltaClass": cls, "sub": f"LY {f(metric, r['ly'])}" if r.get("ly") is not None else None}


def moved(r: dict, metric: str = "sales") -> str:
    y = r.get("yoy")
    if y is None:
        return "with no comparable last year"
    if abs(y) < 0.005:
        return "flat to last year"
    if METRICS[metric].kind == "pct":  # a rate moves in points, not percent of a percent
        return f"{'up' if y > 0 else 'down'} {fmt.bps(abs(r['diff'])).lstrip('+')} from last year"
    return f"{'up' if y > 0 else 'down'} {fmt.pct(abs(y))} from last year"


def sentence_noun(metric: str) -> str:
    """Metric label inside a sentence: words go lower case, acronyms stay."""
    lab = METRICS[metric].label
    return lab if lab.split()[0].isupper() else lab[0].lower() + lab[1:]


def finding(title: str, text: str, tone: str = "neutral") -> dict:
    return {"title": title, "text": text, "tone": tone}


PACE = {("down", "speeding up"): ", and the fall is speeding up", ("down", "easing"): ", and the fall is easing",
        ("down", "steady"): " at a steady pace", ("down", "reversing"): ", though the latest weeks moved back up",
        ("up", "speeding up"): ", and the rise is speeding up", ("up", "easing"): ", though the rise is slowing",
        ("up", "steady"): " at a steady pace", ("up", "reversing"): ", though the latest weeks slipped back"}
TOOL_OF = {"kpi": "get_totals", "breakdown": "break_down", "trend": "get_trend", "driver": "explain_change",
           "funnel": "site_traffic", "fulfillment": "fulfillment", "customer": "customers"}


def record(i: Intent, searched: list | None = None, tool: str | None = None, tiles: list | None = None) -> dict:
    """What one analysis looked at. `searched` lists the other dimensions its result covers, `beside` the other metrics it reports for the same scope."""
    metric, dim, filters, also = i.metric, i.dimension, dict(i.filters), list(searched or [])
    if i.kind == "driver":
        metric, dim = "sales", None
    elif i.kind in ("kpi", "trend"):
        dim = None
    elif i.kind == "funnel":
        metric = metric if METRICS[metric].source == "traffic" else "visits"
        filters = {k: v for k, v in filters.items() if k == "marketing_channel"}
        dim, also = (None, []) if filters else ("marketing_channel", [None])
    elif i.kind == "fulfillment":
        if metric == "short_pick_rate" or dim == "store":
            metric, dim, also = "short_pick_rate", "store", [None]
        else:
            metric, dim, filters = "sales", None if "fulfillment_type" in filters else "fulfillment_type", {**filters, "channel": "ONLINE"}
    elif i.kind == "customer":
        metric, dim, also = "customers", None, ["loyalty_tier"]
    named = {t["label"] for t in tiles or []}
    return {"tool": tool or TOOL_OF[i.kind], "metric": metric, "dimension": dim, "filters": filters, "searched": also,
            "beside": [k for k, m in METRICS.items() if m.label in named and k != metric],
            "start": str(i.period.start), "end": str(i.period.end)}


class Answer:
    """Collects the pieces of one answer; `run` yields them as events."""

    def __init__(self, intent: Intent):
        self.i, self.p = intent, intent.period
        self.scope = describe_scope(intent.filters)
        self.found = True
        self.searched: list[str] = []          # dimensions a driver analysis looked through
        self.movers: dict[str, list[str]] = {}  # and what moved most in each
        self.weeks: list[dict] = []
        self.headline = ""
        self.findings: list[dict] = []
        self.next: list[str] = []
        self.tiles: list[dict] = []
        self.more: list[dict] = []             # further figures the model reads; the page shows only the tiles
        self.charts: list[dict] = []
        self.tables: list[dict] = []
        self.checks: list[dict] = []
        self.sql: list[dict] = []
        self.suggest: list[str] = []

    # ------------------------------------------------------------- helpers
    def add_sql(self, name: str, sql: str):
        self.sql.append({"name": name, "sql": sql})

    def trend_chart(self, metric: str):
        d = A.daily(metric, self.i.filters, self.p)
        self.add_sql(f"{METRICS[metric].label} by {'week' if d['weekly'] else 'day'}", d["sql"])
        if len(d["dates"]) > 1:
            grain = "week" if d["weekly"] else "day"
            self.charts.append({"kind": "line", "title": f"{METRICS[metric].label} by {grain}",
                                "subtitle": f"{self.scope}, {self.p.label}. Last year is aligned to the same weekday.",
                                "x": d["dates"], "ty": d["ty"], "ly": d["ly"], "unit": METRICS[metric].kind})
        return d

    def member_table(self, title: str, metric: str, rows: list[dict], dim: str, additive: bool):
        cols = [{"key": "member", "label": DIM_LABELS[dim]}, {"key": "ty", "label": "This year", "num": True},
                {"key": "ly", "label": "Last year", "num": True}, {"key": "chg", "label": "Change", "num": True, "signed": True}]
        if additive:
            cols.append({"key": "share", "label": "Share", "num": True})
        self.tables.append({"title": title, "columns": cols, "rows": [
            {"member": nice(r["member"]), "ty": f(metric, r["ty"]), "ly": f(metric, r["ly"]) if r["ly"] is not None else "n/a",
             "chg": delta_text(metric, r) or "n/a", "share": fmt.pct(r["share"]) if r.get("share") is not None else "",
             **({"amount": signed_money(r["diff"])} if r["diff"] is not None and METRICS[metric].kind == "money" else {})} for r in rows]})

    # ----------------------------------------------------------- builders
    def kpi(self):
        i, m = self.i, self.i.metric
        t = A.totals(i.filters, self.p)
        self.add_sql("Totals", t["sql"])
        x = t["metrics"]
        if not x["sales"]["ty"]:
            return self.empty()
        r = x[m]
        verb = "were" if METRICS[m].label.endswith("s") else "was"
        self.headline = f"{scope_phrase(i.filters, sentence_noun(m))} {verb} {f(m, r['ty'])} {when(self.p)}, {moved(r, m)}."
        keys = [m] + [k for k in ("sales", "orders", "aov", "aur", "gm_pct", "promo_share") if k != m]
        self.tiles = [tile(k, x[k]) for k in keys[:6]]
        tree = A.comp_tree(x)
        if tree and x["sales"]["diff"]:
            big = max(tree, key=lambda e: abs(e["effect"]))
            self.findings.append(finding(
                "What moved", f"Sales changed by {signed_money(x['sales']['diff'])}. {big['label']} made the largest contribution at "
                f"{signed_money(big['effect'])} ({fmt.change(big['yoy'])}).", "pos" if x["sales"]["diff"] > 0 else "neg"))
            self.checks.append(reconcile("Orders, units per order and price effects add up to the sales change",
                                         [e["effect"] for e in tree], x["sales"]["diff"]))
        g = x["gm_pct"]
        if g["diff"] is not None and abs(g["diff"]) >= 0.002:
            self.findings.append(finding("Margin", f"Gross margin rate was {f('gm_pct', g['ty'])}, {fmt.bps(g['diff'])} against last year.",
                                         "pos" if g["diff"] > 0 else "neg"))
        self.trend_chart(m)
        tail = f"{self.scope if i.filters else 'total sales'}"
        self.suggest = [f"Why did {tail} change?", "Break it down by class" if "class" not in i.filters else "Break it down by region",
                        "What about online?" if i.filters.get("channel") != "ONLINE" else "What about stores?"]

    def breakdown(self):
        i, m, d = self.i, self.i.metric, self.i.dimension
        rate = METRICS[m].kind == "pct"
        if d == "store" and "channel" not in i.filters and METRICS[m].source == "lines":  # online orders have no selling store
            i.filters = {**i.filters, "channel": "STORE"}
            self.scope = describe_scope(i.filters)
        if d == "marketing_channel" and "channel" not in i.filters and METRICS[m].source == "lines":  # store orders have no marketing channel
            i.filters = {**i.filters, "channel": "ONLINE"}
            self.scope = describe_scope(i.filters)
        b = A.breakdown(m, d, i.filters, self.p)
        self.add_sql(f"{METRICS[m].label} by {DIM_LABELS[d].lower()}", b["sql"])
        rows = b["rows"]
        if d == "store":  # closed stores have last year only; keep them out of rankings
            rows = [r for r in rows if (r["ty"] or rate) and r["member"] != "DC / vendor"]
        if not rows:
            return self.empty()
        if i.rank_by == "change" and all(r["diff"] is None for r in rows):  # no year before to rank against
            i.rank_by, i.ascending = "value", False
            i.notes.append("There is no comparable last year for these dates, so this ranks by size, not by change.")
        if i.rank_by == "change":
            rows = [r for r in rows if r["diff"] is not None]
            rows.sort(key=lambda r: r["diff"], reverse=not i.ascending)
            how = "by change from last year"
        else:
            rows.sort(key=lambda r: r["ty"], reverse=not i.ascending)
            how = "lowest first" if i.ascending else "highest first"
        top = rows[:i.top_n]
        r0 = top[0]
        name = DIM_LABELS[d].lower()
        if i.rank_by == "change":
            verb = "fell the most" if i.ascending else "grew the most"
            if (r0["diff"] < 0) != i.ascending:
                verb = "had the weakest growth" if i.ascending else "had the smallest decline"
            amount = signed_money(r0["diff"]) if METRICS[m].kind in ("money", "ratio_money") else (delta_text(m, r0) or "n/a")
            self.headline = (f"{nice(r0['member'])} {verb} of any {name} in {METRICS[m].label.lower()}: {amount} "
                             f"to {f(m, r0['ty'])} {when(self.p)}.")
        else:
            word = "lowest" if i.ascending else "highest"
            share = f", {fmt.pct(r0['share'])} of the total" if r0.get("share") else ""
            self.headline = f"{nice(r0['member'])} had the {word} {sentence_noun(m)} of any {name} {when(self.p)}: {f(m, r0['ty'])}{share}."
        if b["additive"]:
            whole = A.totals(i.filters, self.p, [m])["metrics"][m]
            self.checks.append(reconcile(f"All {name} rows add up to the total", [r["ty"] for r in b["rows"]], whole["ty"]))
            if whole["yoy"] is not None:
                self.findings.append(finding("Total", f"{scope_phrase(i.filters, sentence_noun(m))} came to {f(m, whole['ty'])}, {moved(whole, m)}.",
                                             "pos" if whole["yoy"] >= 0 else "neg"))
        up = [r for r in rows if (r["yoy"] or 0) > 0.005]
        down = [r for r in rows if (r["yoy"] or 0) < -0.005]
        if up or down:
            self.findings.append(finding("Breadth", f"{len(up)} grew and {len(down)} declined, out of {len(rows)}."))
        self.charts.append({"kind": "bars", "title": f"{METRICS[m].label} by {name}", "subtitle": f"{self.scope}, {self.p.label}, {how}",
                            "x": [nice(r["member"]) for r in top], "ty": [r["ty"] for r in top], "ly": [r["ly"] for r in top],
                            "unit": METRICS[m].kind})
        self.member_table(f"{METRICS[m].label} by {name}", m, top, d, b["additive"])
        focus = nice(r0["member"])
        self.suggest = [f"Why did {focus} change?" if d in ("division", "department", "class", "region", "dma") else "Why did sales change?",
                        "Show the trend", "What about online?" if i.filters.get("channel") != "ONLINE" else "What about stores?"]

    def trend(self):
        i, m = self.i, self.i.metric
        if METRICS[m].source == "traffic" and set(i.filters) - {"marketing_channel"}:
            if set(i.filters) - {"marketing_channel", "channel"}:
                i.notes.append("Traffic is measured for the whole site, so product and place filters do not apply here.")
            i.filters = {k: v for k, v in i.filters.items() if k == "marketing_channel"}
            self.scope = describe_scope(i.filters)
        t = A.totals(i.filters, self.p, [m])["metrics"][m]
        if t["ty"] is None:
            return self.empty()
        d = self.trend_chart(m)
        pts = [(v, x) for v, x in zip(d["ty"], d["dates"], strict=True) if v is not None]
        hi, lo = max(pts), min(pts)
        grain = "the week of " if d["weekly"] else ""
        verb = "were" if METRICS[m].label.endswith("s") else "was"
        subject = scope_phrase(i.filters, sentence_noun(m))
        s = A.shape(m, i.filters, self.p)
        if s:
            self.add_sql(f"{METRICS[m].label} by week", s["sql"])
            self.weeks = s["weeks"]
            self.shape_text(s, subject, t)
        else:
            self.headline = f"{subject} {verb} {f(m, t['ty'])} {when(self.p)}, {moved(t, m)}."
        self.findings.append(finding("High and low", f"The peak was {grain}{hi[1]} at {f(m, hi[0])}; the low was {grain}{lo[1]} at {f(m, lo[0])}."))
        ev = [e for e in A.events_in(self.p.start, self.p.end) if e["type"] == "holiday"]
        if ev:
            self.findings.append(finding("Calendar", "Holidays in this window: " + ", ".join(dict.fromkeys(e["name"] for e in ev)) + "."))
        self.tiles = [tile(m, t)]
        self.suggest = (["Conversion by marketing channel, last 6 weeks", "Why did online sales change over the last 6 weeks?"]
                        if METRICS[m].source == "traffic" else ["Why did it change?", "Break it down by class", "Break it down by region"])

    def shape_text(self, s: dict, subject: str, total: dict):
        """How the weeks evolved first, then the same against last year."""
        m, first, last = self.i.metric, s["first"], s["last"]
        rate = METRICS[m].kind == "pct"
        a_week = " a week" if METRICS[m].kind in ("money", "count") else ""
        a, b = f(m, first["ty"]) + a_week, f(m, last["ty"]) + a_week
        if s["direction"] == "flat":
            how = "held steady" if s["swing"] < 0.1 else "ended close to where it started"
            path = f"{how} {when(self.p)}, at {a} in the first full week and {b} in the last"
        else:
            size = (" " + fmt.bps(abs(last["ty"] - first["ty"])).lstrip("+") if rate else
                    " " + fmt.pct(abs(s["change"])) if s["change"] is not None else "")  # no percentage from a zero week
            pace = PACE.get((s["direction"], s["pace"]), "")
            if len(s["weeks"]) < 5:
                pace = pace.replace("latest weeks", "latest week")
            path = f"went from {a} to {b} {when(self.p)}, {s['direction']}{size}{pace}"
        self.headline = f"{subject} {path}. The whole period {'came to' if a_week else 'was'} {f(m, total['ty'])}, {moved(total, m)}."
        big = s["biggest"]
        step = (fmt.bps(big["to"] - big["from"]) if rate else fmt.change(big["change"]) if big["change"] is not None else "A move")
        self.findings.append(finding("Biggest weekly move", f"{step} in the week of {big['week']}, from {f(m, big['from'])} to {f(m, big['to'])}."))
        if first["yoy"] is not None and last["yoy"] is not None:
            y0, y1 = first["yoy"], last["yoy"]
            gap = ("the position against last year has flipped" if y0 * y1 < 0 and min(abs(y0), abs(y1)) >= 0.005 else
                   "the gap is widening" if abs(y1) > abs(y0) + 0.01 else
                   "the gap is narrowing" if abs(y1) < abs(y0) - 0.01 else "the gap is holding")
            self.findings.append(finding("Against last year", f"The first full week was {moved(first, m)} and the last was {moved(last, m)}, so {gap}.",
                                         "" if m in NEUTRAL else "pos" if y1 >= 0 else "neg"))
            if gap.endswith(("widening", "narrowing")) and min(y0 * y1, y0 * (total["yoy"] or 0)) > 0:
                self.headline = f"{self.headline[:-1]}, and {gap}."

    def driver(self):
        i = self.i
        d = A.find_drivers(i.filters, self.p)
        for k, s in d["sql"].items():
            self.add_sql("Totals" if k == "totals" else f"Sales by {DIM_LABELS[k].lower()}", s)
        t = d["totals"]
        s = t["sales"]
        if not s["ty"] or s["ly"] is None:
            return self.empty()
        looked = {"class": d["class_movers"]} if d.get("class_movers") else {}
        looked |= {k: x["rows"] for k, x in d["dims"].items()}
        self.searched = list(looked)
        for k, members in looked.items():
            top = sorted((r for r in members if r["diff"] is not None), key=lambda r: -abs(r["diff"]))[:3]
            self.movers[DIM_LABELS[k]] = [f"{nice(r['member'])} {signed_money(r['diff'])} ({fmt.change(r['yoy'])})" for r in top]
        delta, down = s["diff"], s["diff"] < 0
        word = "down" if down else "up"
        self.headline = f"{scope_phrase(i.filters, 'sales')} were {f('sales', s['ty'])} {when(self.p)}, {word} {fmt.pct(abs(s['yoy']))} ({signed_money(delta)}) from last year."
        self.tiles = [tile(k, t[k]) for k in ("sales", "orders", "aur", "upt", "gm_pct", "promo_share")]
        self.more = [tile(k, t[k]) for k in ("units", "aov")]

        if d["tree"]:
            parts = sorted(d["tree"], key=lambda e: abs(e["effect"]), reverse=True)
            self.findings.append(finding(
                f"{parts[0]['label']} did most of the work",
                f"{parts[0]['label']} moved {fmt.change(parts[0]['yoy'])}, worth {signed_money(parts[0]['effect'])} of the change. "
                f"{parts[1]['label']} contributed {signed_money(parts[1]['effect'])} and {parts[2]['label'].lower()} "
                f"{signed_money(parts[2]['effect'])}.", "neg" if parts[0]["effect"] < 0 else "pos"))
            self.checks.append(reconcile("Orders, units per order and price effects add up to the sales change",
                                         [e["effect"] for e in d["tree"]], delta))
            self.charts.append({"kind": "waterfall", "title": "From last year to this year", "subtitle": f"{self.scope}, {self.p.label}",
                                "labels": ["Last year", *[e["label"] for e in d["tree"]], "This year"],
                                "values": [s["ly"], *[e["effect"] for e in d["tree"]], s["ty"]]})

        if abs(s["yoy"]) < 0.02:
            self.findings.insert(0, finding("A small change", "This is close to last year, so read the drivers below as detail rather than a problem."))

        sib, oth = d["sibling"], d["other_channel"]
        if sib and sib["yoy"] is not None:
            gap = s["yoy"] - sib["yoy"]
            shared = abs(gap) < 0.04
            self.findings.append(finding(
                "Shared with its neighbours" if shared else "Specific to these products",
                f"The rest of {sib['parent']} was {moved(sib)}" + (", so this looks like a wider trend." if shared else ", so most of this is specific to these products.")))
        if oth and oth["yoy"] is not None:
            same = (oth["yoy"] < 0) == down and abs(oth["yoy"]) > abs(s["yoy"]) / 2
            self.findings.append(finding(
                "Both channels moved" if same else "One channel only",
                f"The same products {'in stores' if oth['channel'] == 'STORE' else 'online'} were {moved(oth)}" +
                ("." if same else f", which points to {'the website' if i.filters['channel'] == 'ONLINE' else 'stores'} rather than product demand.")))

        promo = t["promo_share"]
        if promo["diff"] is not None and abs(promo["diff"]) >= 0.03:
            rose = promo["diff"] > 0
            self.findings.append(finding(
                "More sold on promotion" if rose else "Less sold on promotion",
                f"Promo share went from {f('promo_share', promo['ly'])} to {f('promo_share', promo['ty'])} while average unit price moved "
                f"{fmt.change(t['aur']['yoy'])} and margin rate moved {fmt.bps(t['gm_pct']['diff'])}.", "neg" if rose else "pos"))

        movers = d.get("class_movers") or []
        same_way = [r for r in movers if (r["diff"] < 0) == down][:3]
        if same_way and "class" not in i.filters:
            self.findings.append(finding(
                "Where it came from", "Largest contributors: " + ", ".join(f"{r['member']} ({signed_money(r['diff'])})" for r in same_way) + ".",
                "neg" if down else "pos"))
            against = [r for r in d.get("class_offsets") or [] if (r["diff"] < 0) != down][:2]
            if against:
                self.findings.append(finding("Working the other way", ", ".join(f"{r['member']} ({signed_money(r['diff'])})" for r in against) + "."))

        email = None
        if "traffic" in d:
            rows = [r for r in d["traffic"]["rows"] if r["visits"]["yoy"] is not None]
            self.add_sql("Site traffic by marketing channel", d["traffic"]["sql"])
            worst = min(rows, key=lambda r: r["visits"]["yoy"], default=None)
            if worst and worst["visits"]["yoy"] < -0.1:
                email = worst["member"]
                scoped = next((r for r in d["dims"].get("marketing_channel", {}).get("rows", []) if r["member"] == email), None)
                extra = f" Sales here from {email} changed by {signed_money(scoped['diff'])}." if scoped and scoped["diff"] is not None else ""
                self.findings.append(finding(f"{email} traffic fell", f"Site-wide {email} visits were {moved(worst['visits'])}, against "
                                             f"{fmt.change(d['traffic']['totals']['visits']['yoy'])} for all channels.{extra}", "neg"))
        for e in d["events"][:2]:
            where = f" in the {' and '.join(e['regions'])}" if e["regions"] else ""
            touch = f" It affects {', '.join(e['classes'][:3])}." if e["classes"] else ""
            self.findings.append(finding("Calendar and weather", f"{e['name'].split(' (')[0]}{where} fell in {e['year']}'s window only.{touch}"))

        lvl = d["level"]
        rows = [r for r in d["dims"][lvl]["rows"] if r["diff"] is not None]
        rows = sorted(rows, key=lambda r: r["diff"])
        self.checks.append(reconcile(f"{DIM_LABELS[lvl]} changes add up to the total change", [r["diff"] for r in rows], delta))
        self.charts.append({"kind": "contrib", "title": f"Change by {DIM_LABELS[lvl].lower()}", "subtitle": "Dollar change from last year",
                            "x": [nice(r["member"]) for r in rows], "values": [r["diff"] for r in rows]})
        self.member_table(f"Sales by {DIM_LABELS[lvl].lower()}", "sales", sorted(rows, key=lambda r: -abs(r["diff"])), lvl, True)

        if (promo["diff"] or 0) > 0.1 and (t["orders"]["diff"] or 0) < 0:
            self.next.append("Review the promotion depth. Higher promo share has not brought the orders back.")
        if email:
            self.next.append(f"Check what changed in {email} sends and targeting over this window.")
        if oth and oth["yoy"] is not None and not ((oth["yoy"] < 0) == down and abs(oth["yoy"]) > abs(s["yoy"]) / 2):
            self.next.append("Compare the online assortment, price and page experience with stores for these products.")
        self.suggest = ["Show the trend", "Break it down by region" if "region" not in i.filters else "Break it down by class",
                        "What about stores?" if i.filters.get("channel") == "ONLINE" else "What about online?"]

    def funnel(self):
        ch = self.i.filters.get("marketing_channel")
        m = self.i.metric if METRICS[self.i.metric].source == "traffic" else "visits"
        d = A.funnel(self.p, ch)
        self.add_sql("Traffic by marketing channel", d["sql"])
        t, rows = d["totals"], d["rows"]
        who = f"{ch} " if ch else "Site "
        self.headline = f"{who}{METRICS[m].label.lower()} {'were' if m == 'visits' else 'was'} {f(m, t[m]['ty'])} {when(self.p)}, {moved(t[m], m)}."
        self.tiles = [tile(k, t[k]) for k in ("visits", "conversion", "rpv")]
        known = [r for r in rows if r[m]["yoy"] is not None]
        if not ch and known:
            best, worst = max(known, key=lambda r: r[m]["yoy"]), min(known, key=lambda r: r[m]["yoy"])
            self.findings.append(finding("Strongest", f"{best['member']} {METRICS[m].label.lower()}: {f(m, best[m]['ty'])}, {moved(best[m], m)}.", "pos"))
            self.findings.append(finding("Weakest", f"{worst['member']} {METRICS[m].label.lower()}: {f(m, worst[m]['ty'])}, {moved(worst[m], m)}.", "neg"))
            self.charts.append({"kind": "bars", "title": f"{METRICS[m].label} by marketing channel", "subtitle": self.p.label,
                                "x": [r["member"] for r in rows], "ty": [r[m]["ty"] for r in rows], "ly": [r[m]["ly"] for r in rows],
                                "unit": METRICS[m].kind})
        else:
            keep, self.i.filters = self.i.filters, {"marketing_channel": ch} if ch else {}
            self.trend_chart(m)
            self.i.filters = keep
        extra = set(self.i.filters) - {"marketing_channel", "channel"}
        if extra or self.i.filters.get("channel") == "STORE":
            self.findings.append(finding("Scope", "Traffic is measured for the whole site, so product, place and store filters do not apply here."))
        cols = [{"key": "member", "label": "Marketing channel"}]
        for k in ("visits", "conversion", "rpv"):
            cols += [{"key": k, "label": METRICS[k].label, "num": True}, {"key": k + "_d", "label": f"{METRICS[k].label} vs LY", "num": True, "signed": True}]
        self.tables.append({"title": "Funnel by marketing channel", "columns": cols, "rows": [
            {"member": r["member"], **{k: f(k, r[k]["ty"]) for k in ("visits", "conversion", "rpv")},
             **{k + "_d": delta_text(k, r[k]) or "n/a" for k in ("visits", "conversion", "rpv")}} for r in rows]})
        self.suggest = ["Conversion by marketing channel, last 6 weeks", "Why did online sales change over the last 6 weeks?",
                        "Email traffic year to date"]

    def fulfillment(self):
        if self.i.filters.get("channel") == "STORE":  # the figures below are online orders, so say so
            self.i.filters = {k: v for k, v in self.i.filters.items() if k != "channel"}
            self.scope = describe_scope(self.i.filters | {"channel": "ONLINE"})
            self.i.notes.append("Fulfillment is measured on online orders, including those that stores ship. In-store purchases are not part of it.")
        d = A.fulfillment(self.i.filters, self.p)
        self.add_sql("Short picks by ship-from store", d["sql"])
        self.add_sql("Online sales by fulfillment type", d["mix"]["sql"])
        r, st = d["short"], d["stores"]
        self.tiles = [tile("short_pick_rate", r)] + [
            {"label": nice(x["member"]), "value": fmt.pct(x["share"]), "sub": f"{f('sales', x['ty'])} of online sales", "delta": None}
            for x in d["mix"]["rows"][:4] if x["share"]]
        if self.i.metric == "short_pick_rate" or self.i.dimension == "store":
            self.headline = f"{f('short_pick_rate', r['ty'])} of allocated units were short-picked {when(self.p)}" + (
                f", {fmt.bps(r['diff'])} against last year." if r["diff"] is not None else ".")
        else:
            ft = self.i.filters.get("fulfillment_type")
            row = next((x for x in d["mix"]["rows"] if x["member"] == ft), None) or (d["mix"]["rows"] or [None])[0]
            if not row:
                return self.empty()
            self.headline = f"{nice(row['member'])} carried {f('sales', row['ty'])} of online sales {when(self.p)}, {moved(row)}."
        avg = d["store_avg"]
        if st and avg:
            hot = [s for s in st if s["rate"] > 2 * avg]
            if hot:
                self.findings.append(finding("Hot spots", f"{len(hot)} store{'s' if len(hot) > 1 else ''} short-pick at more than twice the store average of "
                                             f"{fmt.pct(avg)}: " + ", ".join(f"{s['member']} ({fmt.pct(s['rate'])})" for s in hot[:5]) + ".", "neg"))
                self.next.append("Start with an inventory accuracy count at the hot-spot stores.")
            top = st[:12]
            self.charts.append({"kind": "rank", "title": "Short-pick rate by ship-from store", "subtitle": f"Stores with at least 100 allocated units, {self.p.label}. Dotted line: store average, {fmt.pct(avg)}",
                                "x": [s["member"] for s in top], "values": [s["rate"] for s in top], "unit": "pct", "ref": avg})
            self.tables.append({"title": "Short picks by store", "columns": [
                {"key": "member", "label": "Store"}, {"key": "a", "label": "Allocated units", "num": True},
                {"key": "s", "label": "Short units", "num": True}, {"key": "r", "label": "Rate", "num": True}],
                "rows": [{"member": s["member"], "a": fmt.count(s["allocated"]), "s": fmt.count(s["short"]), "r": fmt.pct(s["rate"])} for s in top]})
        self.checks.append(reconcile("Fulfillment shares add up to 100%", [x["share"] or 0 for x in d["mix"]["rows"]], 1.0))
        self.suggest = ["Short-pick rate by store, last 8 weeks", "Store pickup sales year to date", "Online sales by region"]

    def customer(self):
        d = A.customers(self.i.filters, self.p)
        self.add_sql("Identified customers", d["sql"])
        x = d["metrics"]
        if not x["customers"]["ty"]:
            return self.empty()

        def t(label, r, form):
            return {"label": label, "value": form(r["ty"]), "delta": f"{fmt.change(r['yoy'])} vs LY" if r["yoy"] is not None else None,
                    "deltaClass": "pos" if (r["diff"] or 0) >= 0 else "neg"}

        self.tiles = [t("Active customers", x["customers"], fmt.count), t("New", x["new"], fmt.count), t("Returning", x["returning"], fmt.count),
                      t("Spend per customer", x["spend"], fmt.money), t("Orders per customer", x["frequency"], lambda v: f"{v:.2f}")]
        self.headline = f"{fmt.count(x['customers']['ty'])} identified customers bought {when(self.p)}, {moved(x['customers'])}." + (f" Scope: {self.scope}." if self.i.filters else "")
        self.findings.append(finding("New and returning", f"{fmt.count(x['new']['ty'])} made their first purchase and {fmt.count(x['returning']['ty'])} had bought before."))
        self.findings.append(finding("Spend", f"Spend per customer was {fmt.money(x['spend']['ty'])}, {moved(x['spend'])}."))
        self.findings.append(finding("Coverage", "Guest orders cannot be tied to a customer, so they are not counted here."))
        self.checks.append(reconcile("New and returning add up to active customers", [x["new"]["ty"], x["returning"]["ty"]], x["customers"]["ty"]))
        self.tables.append({"title": "By loyalty tier", "columns": [
            {"key": "member", "label": "Tier"}, {"key": "c", "label": "Customers", "num": True}, {"key": "s", "label": "Sales", "num": True},
            {"key": "chg", "label": "vs LY", "num": True, "signed": True}, {"key": "p", "label": "Spend per customer", "num": True}],
            "rows": [{"member": r["member"], "c": fmt.count(r["customers"]), "s": fmt.money(r["ty"]), "chg": fmt.change(r["yoy"]), "p": fmt.money(r["spend"])}
                     for r in d["tiers"]]})
        self.suggest = ["Sales by loyalty tier year to date", "Customers in the West last month", "Which classes grew the most in the last 4 weeks?"]

    def empty(self):
        self.found = False
        self.headline = f"I found no comparable data for {self.scope} {when(self.p)}."
        self.findings = [finding("What to try", "Widen the period or remove a filter. History starts in January 2023, so earlier comparisons do not exist.")]
        self.suggest = STARTERS[:3]


def run(prompt: str, last: Intent | None = None) -> Iterator[dict]:
    """Yield UI events. The final event carries the intent so the caller can keep session memory."""
    t0 = time.perf_counter()

    def ms() -> int:
        return round((time.perf_counter() - t0) * 1000)

    def step(name: str, detail: str) -> dict:
        return {"type": "trace", "step": name, "detail": detail, "ms": ms()}

    def done(intent: Intent | None, analyses: list[dict]) -> dict:
        return {"type": "done", "ms": ms(), "intent": intent, "engine": "rules", "model": None, "cost_usd": 0.0, "turns": 0,
                "analyses": analyses}

    i = parse(prompt, last)
    if i.kind == "help":
        yield {"type": "message", "text": "Ask me about sales, traffic, margin, promotions, fulfillment or customers. "
                                          "I can also explain why something changed.", "suggestions": STARTERS}
        yield done(None, [])
        return
    if i.kind == "refuse":
        yield {"type": "message", "text": i.refusal, "refused": True, "suggestions": STARTERS[:3]}
        yield done(None, [])
        return

    names = {"kpi": "metric lookup", "driver": "driver analysis", "breakdown": "breakdown", "trend": "trend", "funnel": "traffic and conversion",
             "fulfillment": "fulfillment", "customer": "customers"}
    a = Answer(i)
    yield step("Understood the question", f"{names[i.kind].capitalize()} for {a.scope}" + (" (follow-up)" if i.follow_up else ""))
    yield step("Set the dates", f"{i.period.label}: {i.period.start} to {i.period.end}, compared with {i.period.ly_start} to {i.period.ly_end}")
    getattr(a, i.kind)()
    yield step("Ran the numbers", f"{len(a.sql)} governed quer{'y' if len(a.sql) == 1 else 'ies'}")
    bad = [c for c in a.checks if not c["ok"]]
    yield step("Checked the answer", f"{len(a.checks) - len(bad)} of {len(a.checks)} checks passed" if a.checks else "No reconciliation needed for this answer")
    yield {"type": "narrative", "headline": a.headline, "wording": "rules", "findings": a.findings, "next": a.next, "notes": i.notes}
    if a.tiles:
        yield {"type": "tiles", "items": a.tiles}
    for c in a.charts:
        yield {"type": "chart", **c}
    for t in a.tables:
        yield {"type": "table", **t}
    yield {"type": "evidence", "checks": a.checks, "sql": a.sql, "metric": METRICS[i.metric].label}
    yield {"type": "suggestions", "items": others(a.suggest, prompt)}
    yield done(i, [record(i, a.searched, tiles=a.tiles)] if a.found else [])


def others(suggestions: list[str], prompt: str) -> list[str]:
    asked = prompt.strip(" ?.").lower()
    return [s for s in suggestions if s.strip(" ?.").lower() != asked]
