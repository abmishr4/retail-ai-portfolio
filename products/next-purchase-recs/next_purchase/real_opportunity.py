"""Value expected same-item repeats by the day their grace period expires."""

from datetime import timedelta

from retail_core import real

from .opportunity import SEASON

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
    select *, d + round(cycle * (1 + $grace))::int judged_on, d + round(cycle * 2)::int full_on
    from habits where purchases >= 3 and cycle <= $max_cycle
), pace as (  -- what everyone bought of the item in the 28 days up to each date
    select item_id, date, sum(coalesce(s, 0)) over (partition by item_id order by date rows 27 preceding) sales
    from (select distinct item_id from due)
    cross join (select unnest(generate_series((select min(d) from due) - 28, $end::date, interval 1 day))::date date)
    left join (select item_id, order_date::date date, sum(sales) s from lines group by all) using (item_id, date)
)
select customer_id, due.item_id, d, wholesale, usual_sales, coalesce(next_d <= judged_on, false) on_time,
       full_on <= $end followed, coalesce(next_d > full_on, true) still_missing,
       full_on <= $end - 90 eligible, last_visit > full_on returned,
       later.sales < $season * before.sales faded
from due join pace before on before.item_id = due.item_id and before.date = due.d::date
join pace later on later.item_id = due.item_id and later.date = least(full_on, $end)::date
where judged_on > $start and judged_on <= $end
"""


def _events(end, cfg):
    return real.query(_EVENTS, {"start": end - timedelta(days=364), "end": end,
                                "max_cycle": cfg["max_cycle_days"], "grace": float(cfg["grace_cycles"]), "season": SEASON})


def _value(events) -> float:
    return round(float(events.usual_sales.sum()), 2)


def _summary(due, sales):
    """Every figure narrows the same set of slipped repeats, so each is a true part of the one before it."""
    slipped = due[~due.on_time]
    followed = slipped[slipped.followed]            # a full extra cycle fits before the data ends
    gone = followed[followed.still_missing]
    missing = gone[~gone.faded]                    # the item itself still sells, so it isn't the season or the range
    watched = missing[missing.eligible]             # and another 90 days after that
    back = watched[watched.returned]
    customers = watched.groupby("customer_id").returned.min()   # back after their latest missed repeat
    return {
        "total_sales": round(sales, 2),
        "events": len(due),
        "customers": int(due.customer_id.nunique()),
        "due_value": _value(due),
        "on_time": _value(due[due.on_time]),
        "slipped": _value(slipped),
        "slipped_events": len(slipped),
        "slipped_share_of_sales": round(_value(slipped) / sales, 6) if sales else None,
        "too_recent": _value(slipped[~slipped.followed]),
        "late": _value(followed[~followed.still_missing]),
        "followed": _value(followed),
        "faded": _value(gone[gone.faded]),
        "still_missing": _value(missing),
        "still_missing_events": len(missing),
        "still_missing_share_of_sales": round(_value(missing) / sales, 6) if sales else None,
        "watched": _value(watched),
        "watched_customers": len(customers),
        "returned_customer_share": round(float(customers.mean()), 6) if len(customers) else None,
        "returned_value_share": round(_value(back) / _value(watched), 6) if len(watched) else None,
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
            "Group sales exclude guests. Still missing means not rebought within one full extra cycle, "
            "counted only where that cycle ends inside the data, and only while the item still sells at half "
            "its earlier pace or better. The return shares cover still-missing "
            "repeats with at least 90 more days of data. Returned means any later purchase."
        ),
        "currency": "GBP",
        "retail": _summary(events[~events.wholesale], sales.get(False, 0)),
        "wholesale": _summary(events[events.wholesale], sales.get(True, 0)),
    }
