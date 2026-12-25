"""Value expected same-item repeats by the day their grace period expires."""

from datetime import timedelta

from retail_core import real

_EVENTS = """
with days as (
    select customer_id, item_id, order_date d, wholesale, sum(sales) sales
    from lines where customer_id is not null group by all
), steps as (
    select *, d - lag(d) over w gap, lead(d) over w next_d, row_number() over w purchases,
           avg(sales) over (w rows unbounded preceding) usual_sales,
           max(d) over (partition by customer_id) last_visit
    from days window w as (partition by customer_id, item_id order by d)
), habits as (
    select *, greatest(7, median(gap) over (partition by customer_id, item_id order by d
                                          rows unbounded preceding)) cycle
    from steps
), due as (
    select *, d + round(cycle * (1 + grace))::int judged_on
    from habits cross join unnest($graces) as g(grace)
    where purchases >= 3 and cycle <= $max_cycle
)
select customer_id, item_id, d, wholesale, grace, usual_sales,
       coalesce(next_d <= judged_on, false) on_time, last_visit > judged_on returned,
       judged_on <= $end - 90 eligible
from due where judged_on > $start and judged_on <= $end
"""


def _events(end, cfg):
    return real.query(
        _EVENTS,
        {
            "start": end - timedelta(days=364),
            "end": end,
            "max_cycle": cfg["max_cycle_days"],
            "graces": sorted({0.25, 0.5, 1.0, float(cfg["grace_cycles"])}),
        },
    )


def _summary(group, grace, sales):
    due = group[group.grace == grace]
    late = group[~group.on_time]
    slipped = late[late.grace == grace]
    value = float(slipped.usual_sales.sum())
    eligible = slipped[slipped.eligible]
    came_back = float(eligible.loc[eligible.returned, "usual_sales"].sum())
    gone = float(eligible.loc[~eligible.returned, "usual_sales"].sum())
    sensitivity = {str(g): round(float(late.loc[late.grace == g, "usual_sales"].sum()), 2) for g in (0.25, 0.5, 1.0)}
    return {
        "currency": "GBP",
        "total_sales": round(sales, 2),
        "events": len(due),
        "customers": int(due.customer_id.nunique()),
        "due_value": round(float(due.usual_sales.sum()), 2),
        "on_time": round(float(due.loc[due.on_time, "usual_sales"].sum()), 2),
        "slipped": round(value, 2),
        "slipped_events": len(slipped),
        "slipped_customers": int(slipped.customer_id.nunique()),
        "slipped_customer_came_back": round(came_back, 2),
        "slipped_customer_gone": round(gone, 2),
        "slipped_customer_came_back_share": round(came_back / (came_back + gone), 6) if came_back + gone else None,
        "eligible_slipped_events": len(eligible),
        "eligible_slipped_share": round(len(eligible) / len(slipped), 6) if len(slipped) else None,
        "share_of_sales": round(value / sales, 6) if sales else None,
        "slipped_after_full_extra_cycle": sensitivity["1.0"],
        "robustness": sensitivity,
    }


def size(cfg: dict) -> dict | None:
    if not real.available():
        return None
    _, end = real.date_range()
    start = end - timedelta(days=363)
    events = _events(end, cfg)
    totals = real.query(
        """select wholesale, sum(sales) filter (customer_id is not null) sales,
                  sum(sales) filter (customer_id is null) guests from lines
                           where order_date between ? and ? group by wholesale""",
        [start, end],
    )
    sales = totals.set_index("wholesale").sales.fillna(0).to_dict()
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "days": 364,
        "guest_sales": round(float(totals.guests.sum()), 2),
        "note": (
            "The dataset includes many wholesalers. We classify identified customers with a median "
            "order of 500 net units or more as wholesale. Retail still includes small trade buyers. "
            "Group sales exclude guests. The return split covers slipped events with at least 90 days "
            "of follow-up. Came back means any purchase after judgment through the end of the data. "
            "The came-back share is by value."
        ),
        "currency": "GBP",
        "retail": _summary(events[~events.wholesale], cfg["grace_cycles"], sales.get(False, 0)),
        "wholesale": _summary(events[events.wholesale], cfg["grace_cycles"], sales.get(True, 0)),
    }
