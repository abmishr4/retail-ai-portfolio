"""Evidence builders: every number the agent can say comes from a function here.

Each builder runs fixed SQL templates with bound parameters and returns plain
dicts plus the SQL it ran, so the UI can show its work.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd

from retail_core.fiscal import Period

from .data import events_in, hierarchy, q
from .semantic import DIMENSIONS, METRICS, where

DATA_START = date(2023, 1, 29)
CORE = ["sales", "units", "orders", "aov", "aur", "upt", "gm", "gm_pct", "promo_share", "clearance_share"]


def has_ly(p: Period) -> bool:
    """Comparable only if history covers it and the two windows do not overlap."""
    return p.ly_start >= DATA_START and p.days <= 364


def _num(v):
    return None if v is None or pd.isna(v) else float(v)


def _yoy(ty, ly):
    return None if ty is None or not ly else ty / ly - 1


def _table(metric: str) -> tuple[str, str]:
    src = METRICS[metric].source
    return {"lines": ("lines", "order_date"), "traffic": ("traffic", "date"), "shipments": ("ship", "order_date")}[src]


def _split_sql(metrics: list[str], group: str | None, filters: dict, table: str, dcol: str) -> tuple[str, list]:
    cond, params = where(filters)
    cols = ", ".join(f"{METRICS[m].sql} as {m}" for m in metrics)
    g = f"{group} as member, " if group else ""
    sql = (f"select {g}case when {dcol} between ? and ? then 'TY' else 'LY' end as yr, {cols}\n"
           f"from {table}\nwhere ({dcol} between ? and ? or {dcol} between ? and ?) and {cond}\n"
           f"group by all")
    return sql, params


def _run_split(metrics, group, filters, p: Period, table="lines", dcol="order_date"):
    sql, params = _split_sql(metrics, group, filters, table, dcol)
    df = q(sql, [p.start, p.end, p.start, p.end, p.ly_start, p.ly_end, *params])
    return df, sql


def totals(filters: dict, p: Period, metrics: list[str] | None = None) -> dict:
    """TY, LY and YoY for a set of metrics that share one source table."""
    metrics = metrics or CORE
    table, dcol = _table(metrics[0])
    df, sql = _run_split(metrics, None, filters, p, table, dcol)
    df = df.set_index("yr")
    out = {}
    for m in metrics:
        ty = _num(df[m].get("TY")) if "TY" in df.index else None
        ly = _num(df[m].get("LY")) if "LY" in df.index and has_ly(p) else None
        diff = None if ty is None or ly is None else ty - ly
        out[m] = {"ty": ty, "ly": ly, "yoy": _yoy(ty, ly), "diff": diff}
    return {"metrics": out, "sql": sql}


def breakdown(metric: str, dim: str, filters: dict, p: Period) -> dict:
    """Metric by member with YoY. For additive metrics, also share and contribution to the change."""
    table, dcol = _table(metric)
    df, sql = _run_split([metric], DIMENSIONS[dim], filters, p, table, dcol)
    if dim == "loyalty_tier":
        df["member"] = df["member"].fillna("Guest")  # bought without an account
    df = df[df["member"].notna()]
    wide = df.pivot(index="member", columns="yr", values=metric).reindex(columns=["TY", "LY"])
    additive = METRICS[metric].kind in ("money", "count") and metric != "orders"
    t_ty, t_ly = wide["TY"].sum(), wide["LY"].sum()
    rows = []
    for member, r in wide.iterrows():
        ty, ly = _num(r["TY"]), _num(r["LY"]) if has_ly(p) else None
        if additive:
            ty = ty or 0.0
            ly = (ly or 0.0) if has_ly(p) else None
        if ty is None:
            continue
        rows.append({"member": member, "ty": ty, "ly": ly, "yoy": _yoy(ty, ly),
                     "diff": None if ly is None else ty - ly,
                     "share": ty / t_ty if additive and t_ty else None})
    rows.sort(key=lambda x: -x["ty"])
    return {"rows": rows, "sql": sql, "additive": additive,
            "total_ty": float(t_ty) if additive else None,
            "total_ly": float(t_ly) if additive and has_ly(p) else None}


def daily(metric: str, filters: dict, p: Period, weekly: bool | None = None) -> dict:
    """Daily (or weekly for long periods) series with last year aligned by weekday."""
    table, dcol = _table(metric)
    cond, params = where(filters)
    weekly = p.days > 70 if weekly is None else weekly
    bucket = "c.week_start" if weekly else "c.date"
    expr = METRICS[metric].sql
    # A day or week with no rows is a true zero for sums and counts, and unknown (null) for ratios.
    empty = "0" if METRICS[metric].kind in ("money", "count") else "null"
    sql = (f"with c as (select date, date_ly, week_start from dim_calendar where date between ? and ?),\n"
           f"ty as (select {bucket} as d, {expr} as v from {table} t join c on t.{dcol} = c.date where {cond} group by 1),\n"
           f"ly as (select {bucket} as d, {expr} as v from {table} t join c on t.{dcol} = c.date_ly where {cond} group by 1)\n"
           f"select b.d, coalesce(ty.v, {empty}) as ty, coalesce(ly.v, {empty}) as ly\n"
           f"from (select distinct {bucket} as d from c) b left join ty using (d) left join ly using (d) order by 1")
    df = q(sql, [p.start, p.end, *params, *params])
    return {"dates": [str(x)[:10] for x in df["d"]], "ty": [_num(x) for x in df["ty"]],
            "ly": [_num(x) for x in df["ly"]] if has_ly(p) else [], "weekly": weekly, "sql": sql}


def shape(metric: str, filters: dict, p: Period) -> dict | None:
    """How a metric moved across the full fiscal weeks of a period.

    A week at zero is a week like any other. None with fewer than two full weeks, or when a week has
    nothing to measure, because the remaining weeks would no longer follow one another.
    `pace` compares the average weekly step in the first and second half: a fall whose later
    steps are smaller is easing, and one whose later steps point up is reversing.
    """
    d = daily(metric, filters, p, weekly=True)
    ly = d["ly"] or [None] * len(d["dates"])
    weeks = [{"week": w, "ty": a, "ly": b, "yoy": _yoy(a, b), "diff": None if a is None or b is None else a - b}
             for w, a, b in zip(d["dates"], d["ty"], ly, strict=True)
             if p.start <= date.fromisoformat(w) and date.fromisoformat(w) + timedelta(days=6) <= p.end]
    if len(weeks) < 2 or any(w["ty"] is None for w in weeks):
        return None
    first, last = weeks[0], weeks[-1]
    pairs = list(zip(weeks, weeks[1:], strict=False))
    size = abs(first["ty"]) or max(abs(w["ty"]) for w in weeks) or 1.0  # what a step is measured against
    move = (last["ty"] - first["ty"]) / size
    direction = "flat" if abs(move) < 0.02 else "up" if move > 0 else "down"
    pace = None
    if direction != "flat" and len(pairs) >= 2:
        toward = 1 if move > 0 else -1
        steps = [toward * (b["ty"] - a["ty"]) / size for a, b in pairs]
        half = len(steps) // 2
        early, late = sum(steps[:half]) / half, sum(steps[-half:]) / half
        pace = "reversing" if late < -0.005 else "speeding up" if late > early + 0.01 else "easing" if late < early - 0.01 else "steady"
        if (pace in ("easing", "reversing") and steps[-1] > early) or (pace == "speeding up" and steps[-1] < early):
            pace = None  # the latest week disagrees, so make no claim
        if len(pairs) == 2 and pace != "reversing":
            pace = None  # two steps show a turn, not a pace
    a, b = max(pairs, key=lambda x: abs(x[1]["ty"] - x[0]["ty"]))
    return {"weeks": weeks, "first": first, "last": last, "change": _yoy(last["ty"], first["ty"]), "direction": direction, "pace": pace,
            "swing": max(abs(w["ty"] - first["ty"]) for w in weeks) / size,  # the furthest any week got from the first
            "biggest": {"week": b["week"], "from": a["ty"], "to": b["ty"], "change": _yoy(b["ty"], a["ty"])}, "sql": d["sql"]}


def comp_tree(t: dict) -> list[dict]:
    """Split a sales change into orders, units per order and price per unit.

    Sales = Orders x UPT x AUR, so ln(Sales) changes add up exactly. Each
    factor gets its share of the log change, scaled to dollars, which leaves
    no unexplained interaction term.
    """
    s, o, u, a = (t[k] for k in ("sales", "orders", "upt", "aur"))
    if any(not x["ty"] or not x["ly"] for x in (s, o, u, a)):
        return []
    logs = {k: math.log(x["ty"] / x["ly"]) for k, x in (("orders", o), ("upt", u), ("aur", a))}
    total = math.log(s["ty"] / s["ly"])
    delta = s["ty"] - s["ly"]
    scale = delta / total if abs(total) > 1e-9 else (s["ty"] + s["ly"]) / 2
    names = {"orders": "Orders", "upt": "Units per order", "aur": "Average unit price"}
    return [{"key": k, "label": names[k], "effect": v * scale, "yoy": t[k]["yoy"]} for k, v in logs.items()]


def concentration(rows: list[dict]) -> float:
    """How much of the gross movement sits in the single largest mover (0 to 1)."""
    d = [abs(r["diff"] or 0) for r in rows]
    return max(d) / sum(d) if d and sum(d) else 0.0


def find_drivers(filters: dict, p: Period) -> dict:
    """Search the governed dimensions for where a sales change came from."""
    t = totals(filters, p)
    m = t["metrics"]
    out = {"totals": m, "tree": comp_tree(m), "sql": {"totals": t["sql"]}, "dims": {}}
    delta = m["sales"]["diff"] or 0.0
    if "class" in filters:
        level = "brand"
    elif "department" in filters:
        level = "class"
    elif "division" in filters:
        level = "department"
    else:
        level = "division"
    dims = [level] + [d for d in ("channel", "region", "price_type") if d not in filters]
    if filters.get("channel") != "STORE":
        dims.append("marketing_channel")
    for d in dims:
        if d == "region" and ("dma" in filters or "store" in filters):
            continue
        b = breakdown("sales", d, filters, p)
        out["dims"][d] = {"rows": b["rows"], "concentration": concentration(b["rows"])}
        out["sql"][d] = b["sql"]
    out["level"] = level

    # Classes that moved most, whatever the level asked about.
    if "class" not in filters:
        cls = breakdown("sales", "class", filters, p)["rows"]
        out["class_movers"] = sorted((r for r in cls if r["diff"] is not None), key=lambda r: r["diff"] * (1 if delta < 0 else -1))[:5]
        out["class_offsets"] = sorted((r for r in cls if r["diff"] is not None), key=lambda r: r["diff"] * (-1 if delta < 0 else 1))[:3]

    # Sibling check: is this specific to the product, or shared by its neighbours?
    out["sibling"] = None
    if "class" in filters or "department" in filters:
        h = hierarchy()
        child, parent = ("class", "department") if "class" in filters else ("department", "division")
        up = h.loc[h[child] == filters[child], parent].iloc[0]
        f2 = {k: v for k, v in filters.items() if k not in ("class", "department", "division")} | {parent: up}
        rows = [r for r in breakdown("sales", child, f2, p)["rows"] if r["member"] != filters[child]]
        ty, ly = sum(r["ty"] for r in rows), sum(r["ly"] or 0 for r in rows)
        out["sibling"] = {"parent": up, "ty": ty, "ly": ly, "yoy": _yoy(ty, ly)}
    # Same scope in the other channel.
    out["other_channel"] = None
    if "channel" in filters and "marketing_channel" not in filters and "fulfillment_type" not in filters:
        other = "STORE" if filters["channel"] == "ONLINE" else "ONLINE"
        o = totals({**filters, "channel": other}, p, ["sales"])["metrics"]["sales"]
        out["other_channel"] = {"channel": other, **o}
    if filters.get("channel") != "STORE":
        out["traffic"] = funnel(p)
    out["events"] = event_context(filters, p)
    return out


def funnel(p: Period, channel: str | None = None) -> dict:
    """Site-wide visits, conversion and revenue per visit by marketing channel."""
    f = {"marketing_channel": channel} if channel else {}
    keys = ["visits", "conversion", "rpv"]
    df, sql = _run_split(keys, "marketing_channel", f, p, "traffic", "date")
    rows = []
    for member, g in df.groupby("member"):
        g = g.set_index("yr")
        r = {"member": member}
        for k in keys:
            ty, ly = _num(g[k].get("TY")), _num(g[k].get("LY")) if has_ly(p) else None
            r[k] = {"ty": ty, "ly": ly, "yoy": _yoy(ty, ly), "diff": None if ly is None or ty is None else ty - ly}
        rows.append(r)
    rows.sort(key=lambda r: -(r["visits"]["ty"] or 0))
    return {"rows": rows, "totals": totals(f, p, keys)["metrics"], "sql": sql}


def fulfillment(filters: dict, p: Period) -> dict:
    """Online fulfillment mix, and short picks by ship-from location."""
    f = {k: v for k, v in filters.items() if k != "channel"}
    mix = breakdown("sales", "fulfillment_type", {**f, "channel": "ONLINE"}, p)
    ship = totals(f, p, ["short_pick_rate"])
    cond, params = where(f)
    sql = ("select store_name as member, sum(allocated_units) as allocated, sum(short_units) as short,\n"
           "       sum(short_units) / sum(allocated_units) as rate\nfrom ship\n"
           f"where order_date between ? and ? and is_store and {cond}\n"
           "group by 1 having sum(allocated_units) >= 100 order by rate desc")
    stores = q(sql, [p.start, p.end, *params])
    tot = float(stores["allocated"].sum())
    return {"mix": mix, "short": ship["metrics"]["short_pick_rate"], "stores": stores.to_dict("records"),
            "store_avg": float(stores["short"].sum()) / tot if tot else None, "sql": sql}


def customers(filters: dict, p: Period) -> dict:
    """Identified customers: active, new, returning and spend per customer, in aggregate only."""
    cond, params = where(filters)
    sql = (f"with a as (select customer_id, case when order_date between ? and ? then 'TY' else 'LY' end yr,\n"
           f"           sum(sales) sales, count(distinct order_id) orders, any_value(loyalty_tier) tier from lines\n"
           f"           where customer_id is not null and (order_date between ? and ? or order_date between ? and ?) and {cond}\n"
           f"           group by 1, 2),\n"
           f"f as (select customer_id, min(order_date) first_date from lines where customer_id is not null group by 1)\n"
           f"select yr, tier, first_date >= (case when yr = 'TY' then ? else ? end) as is_new, count(*) customers,\n"
           f"       sum(a.sales) sales, sum(a.orders) orders\nfrom a join f using (customer_id) group by all")
    df = q(sql, [p.start, p.end, p.start, p.end, p.ly_start, p.ly_end, *params, p.start, p.ly_start])

    def agg(yr, **kw):
        d = df[df.yr == yr]
        for k, v in kw.items():
            d = d[d[k] == v]
        return float(d.customers.sum()), float(d.sales.sum()), float(d.orders.sum())

    ly_ok = has_ly(p)

    def pack(ty, ly):
        return {"ty": ty, "ly": ly if ly_ok else None, "yoy": _yoy(ty, ly) if ly_ok else None,
                "diff": ty - ly if ly_ok and ly is not None else None}

    def ratio(n, d):
        return n / d if d else None

    (c1, s1, o1), (c0, s0, o0) = agg("TY"), agg("LY")
    out = {"customers": pack(c1, c0), "new": pack(agg("TY", is_new=True)[0], agg("LY", is_new=True)[0]),
           "returning": pack(agg("TY", is_new=False)[0], agg("LY", is_new=False)[0]),
           "spend": pack(ratio(s1, c1), ratio(s0, c0)), "frequency": pack(ratio(o1, c1), ratio(o0, c0))}
    tiers = []
    for tier in sorted(df.tier.dropna().unique()):
        (n1, v1, _), (_, v0, _) = agg("TY", tier=tier), agg("LY", tier=tier)
        tiers.append({"member": tier, "customers": n1, "ty": v1, "ly": v0 if ly_ok else None,
                      "yoy": _yoy(v1, v0) if ly_ok else None, "spend": ratio(v1, n1)})
    return {"metrics": out, "tiers": tiers, "sql": sql}


def event_context(filters: dict, p: Period) -> list[dict]:
    """Holidays or weather that fall in one window but not the other, or touch the scope directly."""
    ty = {e["name"]: e for e in events_in(p.start, p.end)}
    ly = {e["name"]: e for e in events_in(p.ly_start, p.ly_end)}
    h = hierarchy()
    scope = set(h["class"])
    for k in ("division", "department", "class"):
        if k in filters:
            scope &= set(h.loc[h[k] == filters[k], "class"])
    out = []
    for name in set(ty) ^ set(ly):
        e = ty.get(name) or ly[name]
        if e["regions"] and filters.get("region") and filters["region"] not in e["regions"]:
            continue
        touched = sorted(scope & set(e["classes"] or []))
        if e["classes"] and not touched:
            continue
        if not e["classes"] and e["type"] != "holiday":
            continue
        out.append({"name": name, "year": "this year" if name in ty else "last year", "start": e["start"],
                    "type": e["type"], "classes": touched, "description": e["description"],
                    "regions": e["regions"]})
    return sorted(out, key=lambda e: e["start"])
