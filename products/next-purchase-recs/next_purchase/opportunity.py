"""Size the prize: what is a repeat purchase that doesn't happen worth?

Each purchase that completes a habit creates exactly one "due" event for the next one, so no
sale is counted twice. An event is judged once, when its grace period ends:

    due -> came back on time | bought something similar | slipped
    slipped -> cannot be contacted | no longer sold online | winnable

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
    select h.*, d + cast(round(cycle * (1 + $grace)) as integer) judged_on
    from habits h join dim_class c using (class_id)
    where cycle <= $max_cycle and (purchases >= 3 or (purchases = 2 and c.replenish_days is not null))
), judged as (
    select * from due where judged_on <= $end and judged_on > $start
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
            else 'winnable' end outcome
from judged j join dim_customer m using (customer_id) join dim_class c using (class_id)
left join online o using (style_id)
"""

OUTCOMES = ["on_time", "similar", "no_contact", "not_online", "winnable"]


def _year(end: date, cfg: dict, grace: float):
    params = {"end": end, "start": end - timedelta(days=364), "grace": grace, "max_cycle": cfg["max_cycle_days"]}
    sql = _EVENTS
    for key, value in params.items():
        sql = sql.replace(f"${key}", f"DATE '{value}'" if isinstance(value, date) else str(float(value)))
    return db.query(sql)


def _value(events, outcome: str) -> float:
    return round(float(events.loc[events["outcome"] == outcome, "usual_sales"].sum()), 2)


def size(as_of: date, cfg: dict) -> dict:
    events = _year(as_of, cfg, cfg["grace_cycles"])
    before = _year(as_of - timedelta(days=364), cfg, cfg["grace_cycles"])
    patient = _year(as_of, cfg, 1.0)
    win = events[events["outcome"] == "winnable"]
    total_sales = float(db.scalar("select sum(sales) from fact_order_lines where order_date > ? and order_date <= ?",
                                  [as_of - timedelta(days=364), as_of]))
    by_class = win.groupby("class_name")["usual_sales"].agg(["sum", "size"]).sort_values("sum", ascending=False)
    winnable = _value(events, "winnable")
    return {
        "days": 364,
        "due_value": round(float(events["usual_sales"].sum()), 2),
        "due_events": int(len(events)),
        "outcomes": {o: _value(events, o) for o in OUTCOMES},
        "winnable_events": int(len(win)),
        "winnable_members": int(win["customer_id"].nunique()),
        "winnable_margin_rate": round(1 - float(win["usual_cost"].sum()) / winnable, 4),
        "winnable_share_of_sales": round(winnable / total_sales, 5),
        "total_sales": round(total_sales, 2),
        "winnable_year_before": _value(before, "winnable"),
        "winnable_after_full_extra_cycle": _value(patient, "winnable"),
        "by_class": [{"class_name": k, "value": round(float(r["sum"]), 2), "events": int(r["size"])}
                     for k, r in by_class.iterrows()],
        "assumptions": {k: cfg[k] for k in ("grace_cycles", "max_cycle_days")},
    }
