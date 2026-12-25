"""Size the prize: what is a repeat purchase that doesn't happen worth?

Each purchase that completes a habit creates exactly one "due" event for the next one, so no
sale is counted twice. An event is judged when its grace period ends, and a slipped one again after a full extra cycle:

    due -> came back on time | bought something similar | slipped
    slipped -> cannot be contacted | no longer sold online | came back late | too recent to tell
               | season over | lost

A season is over when the whole category sells less than half of what it did at the last purchase.
Without that rule, every customer who stops buying fertilizer in summer looks lost.

Nothing here assumes a campaign works. The share that a reminder wins back is the reader's
assumption, and stays in the UI.
"""
from __future__ import annotations

from datetime import date, timedelta

from retail_core import db

_EVENTS = """
with days as (
    select customer_id, style_id, any_value(class_id) class_id, order_date d, sum(sales) sales, sum(cost) cost
    from fact_order_lines where customer_id is not null and order_date <= $end
    group by customer_id, style_id, order_date
), steps as (
    select *, d - lag(d) over w gap, row_number() over w purchases, lead(d) over w next_d,
           avg(sales) over (w rows unbounded preceding) usual_sales,
           avg(cost) over (w rows unbounded preceding) usual_cost
    from days window w as (partition by customer_id, style_id order by d)
), habits as (
    select *, greatest(median(gap) over (partition by customer_id, style_id order by d
                                         rows unbounded preceding), 7) cycle from steps
), due as (
    select h.*, d + cast(round(cycle * (1 + $grace)) as integer) judged_on,
           d + cast(round(cycle * 2) as integer) full_on
    from habits h join dim_class c using (class_id)
    where cycle <= $max_cycle and (purchases >= 3 or (purchases = 2 and c.replenish_days is not null))
), judged as (
    select * from due where judged_on <= $end and judged_on > $start
), pace as (  -- category sales in the 28 days up to each date
    select class_id, date, sum(coalesce(s, 0)) over (partition by class_id order by date rows 27 preceding) sales
    from (select class_id from dim_class) cross join (select date from dim_calendar where date <= $end)
    left join (select class_id, order_date date, sum(sales) s from fact_order_lines group by all) using (class_id, date)
), online as (
    select style_id, bool_or(is_online and is_active) online from dim_online_catalog group by style_id
)
select j.customer_id, c.class_name, usual_sales, usual_cost,
       case when next_d <= judged_on then 'on_time'
            when exists (select 1 from fact_order_lines l where l.customer_id = j.customer_id
                         and l.class_id = j.class_id and l.order_date > j.d and l.order_date <= j.judged_on)
                 then 'similar'
            when not (m.email_opt_in or m.sms_opt_in) then 'no_contact'
            when not coalesce(o.online, false) then 'not_online'
            when exists (select 1 from fact_order_lines l where l.customer_id = j.customer_id and l.class_id = j.class_id
                         and l.order_date > j.d and l.order_date <= least(j.full_on, $end)) then 'late'
            when full_on > $end then 'too_recent'
            when later.sales < $season * before.sales then 'season_over'
            else 'lost' end outcome
from judged j join dim_customer m using (customer_id) join dim_class c using (class_id)
left join online o using (style_id)
join pace before on before.class_id = j.class_id and before.date = j.d
join pace later on later.class_id = j.class_id and later.date = least(j.full_on, $end)
"""

OUTCOMES = ["on_time", "similar", "no_contact", "not_online", "late", "too_recent", "season_over", "lost"]
SEASON = 0.5  # a category selling below this share of its earlier pace is out of season


def _year(end: date, cfg: dict, grace: float):
    params = {"end": end, "start": end - timedelta(days=364), "grace": grace, "max_cycle": cfg["max_cycle_days"], "season": SEASON}
    sql = _EVENTS
    for key, value in params.items():
        sql = sql.replace(f"${key}", f"DATE '{value}'" if isinstance(value, date) else str(float(value)))
    return db.query(sql)


def _value(events, outcome: str) -> float:
    return round(float(events.loc[events["outcome"] == outcome, "usual_sales"].sum()), 2)


def size(as_of: date, cfg: dict) -> dict:
    events = _year(as_of, cfg, cfg["grace_cycles"])
    before = _year(as_of - timedelta(days=364), cfg, cfg["grace_cycles"])
    lost = events[events["outcome"] == "lost"]
    total_sales = float(db.scalar("select sum(sales) from fact_order_lines where order_date > ? and order_date <= ?",
                                  [as_of - timedelta(days=364), as_of]))
    by_class = lost.groupby("class_name")["usual_sales"].agg(["sum", "size"]).sort_values("sum", ascending=False)
    lost_value = _value(events, "lost")
    return {
        "days": 364,
        "due_value": round(float(events["usual_sales"].sum()), 2),
        "due_events": int(len(events)),
        "outcomes": {o: _value(events, o) for o in OUTCOMES},
        "lost_events": int(len(lost)),
        "lost_members": int(lost["customer_id"].nunique()),
        "lost_margin_rate": round(1 - float(lost["usual_cost"].sum()) / lost_value, 4),
        "lost_share_of_sales": round(lost_value / total_sales, 5),
        "total_sales": round(total_sales, 2),
        "lost_year_before": _value(before, "lost"),
        "by_class": [{"class_name": k, "value": round(float(r["sum"]), 2), "events": int(r["size"])}
                     for k, r in by_class.iterrows()],
        "assumptions": {k: cfg[k] for k in ("grace_cycles", "max_cycle_days")},
    }
