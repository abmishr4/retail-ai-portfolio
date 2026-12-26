"""What a discount would do to a category's sales and margin, learned from past promotions."""

import json

import numpy as np
import pandas as pd

from retail_core import db

DEEPEST = 30  # percent; the deepest past promotion, so the simulator never guesses beyond it
PAD = pd.Timedelta(days=21)
SHRINK = 2  # events before a category's own rate outweighs the average; chosen on earlier years only


def daily_history():
    """Units, sales and cost per category and day, plus which days each category was on promotion."""
    lines = db.query(
        """select order_date as date, class_name, sum(units) units, sum(sales) sales, sum(cost) cost
        from fact_order_lines join dim_class using(class_id) where order_date<=? group by 1,2""",
        [db.as_of_date()],
    )
    lines.date = pd.to_datetime(lines.date)
    wide = lines.pivot(index="date", columns="class_name").asfreq("D").fillna(0)
    events = db.query(
        """select p.scope, p.start_date, p.end_date, p.discount_pct discount, c.class_name
        from dim_promotion p join dim_class c on p.scope='ALL'
        or (p.scope='DIVISION' and p.scope_value=c.division_name) or (p.scope='CLASS' and p.scope_value=c.class_name)
        where p.start_date<=?""",
        [db.as_of_date()],
    )
    events.start_date, events.end_date = pd.to_datetime(events.start_date), pd.to_datetime(events.end_date)
    on = pd.DataFrame(False, wide.index, wide["units"].columns)
    for e in events.itertuples():
        on.loc[e.start_date : e.end_date, e.class_name] = True
    return wide, events, on


def measure(wide, events, on):
    """Compare each single-category event with that category's usual share in the three weeks either side."""
    units, sales = wide["units"], wide["sales"]
    total = units.sum(axis=1)
    rows = []
    for e in events[events.scope == "CLASS"].itertuples():
        name = e.class_name
        during = units.loc[e.start_date : e.end_date].index
        near = units.loc[e.start_date - PAD : e.end_date + PAD].index
        quiet = near[~on.loc[near, name]]
        if len(during) < 4 or len(quiet) < 10 or not units.loc[quiet, name].sum():
            continue
        expected = units.loc[quiet, name].sum() / total[quiet].sum() * total[during].sum()
        price = sales.loc[during, name].sum() / units.loc[during, name].sum()
        usual = sales.loc[quiet, name].sum() / units.loc[quiet, name].sum()
        rows.append((name, e.start_date, e.discount, units.loc[during, name].sum(), expected, price / usual))
    return pd.DataFrame(rows, columns=["class_name", "start", "discount", "units", "expected", "price_ratio"])


def slopes(events):
    """Extra units per point of discount: each category's own rate, pulled toward the average of all."""
    x, w = events.discount, events.expected
    y = events.units / w - 1
    pooled = (w * x * y).sum() / (w * x * x).sum()
    paid = (w * x * (1 - events.price_ratio)).sum() / (w * x * x).sum()
    parts = events.assign(xy=w * x * y, xx=w * x * x).groupby("class_name").agg(xy=("xy", "sum"), xx=("xx", "sum"), n=("xx", "size"))
    trust = parts.n / (parts.n + SHRINK)
    return pooled, paid, trust * parts.xy / parts.xx + (1 - trust) * pooled


def score(events):
    """Fit on earlier years, then predict the units sold in the latest year's promotions."""
    cut = pd.Timestamp(db.as_of_date()) - pd.Timedelta(days=364)
    past, late = events[events.start < cut], events[events.start >= cut]
    pooled, _, own = slopes(past)
    guess = late.expected * (1 + late.class_name.map(own).fillna(pooled) * late.discount)
    miss = lambda p: float((p - late.units).abs().sum() / late.units.sum())  # noqa: E731
    return dict(events=len(late), error=miss(guess), error_without_lift=miss(late.expected))


def fit(out):
    wide, promotions, on = daily_history()
    events = measure(wide, promotions, on)
    pooled, paid, own = slopes(events)
    recent = wide.index > wide.index[-1] - pd.Timedelta(days=364)
    rows = []
    for name in wide["units"].columns:
        quiet = recent & ~on[name].to_numpy()
        units, sales, cost = (wide[k].loc[quiet, name].sum() for k in ("units", "sales", "cost"))
        rows.append(dict(class_name=name, lift=float(own.get(name, pooled)), price=sales / units, cost=cost / units,
                         events=int((events.class_name == name).sum())))
    pd.DataFrame(rows).to_parquet(out / "discount.parquet", index=False)
    facts = dict(events=len(events), lift=float(pooled), paid=float(paid), last_promotion=str(promotions.end_date.max().date()), test=score(events))
    (out / "discount.json").write_text(json.dumps(facts))


def curve(units, price, cost, lift, paid, stock=np.inf):
    """Sales and margin at every whole-percent discount from none to the deepest one seen."""
    d = np.arange(DEEPEST + 1) / 100
    sold = np.minimum(units * (1 + lift * d), stock)
    sales = sold * price * (1 - paid * d)
    return pd.DataFrame(dict(discount=np.arange(DEEPEST + 1), units=sold, sales=sales, margin=sales - sold * cost))


def deepest_free(line):
    """The deepest discount that still earns at least the full-price margin, with no loss on the way there."""
    loses = line.margin < line.margin.iloc[0] - 1e-9
    return int(line.discount[loses].min()) - 1 if loses.any() else DEEPEST


def by_day(out, class_name):
    """The daily forecast for one category: its weekly share spread by the division's daily shape."""
    weekly = pd.read_parquet(out / "class_weekly.parquet")
    weekly = weekly[weekly.class_name == class_name].set_index("week_end")
    daily = pd.read_parquet(out / "forecast_daily.parquet")
    daily = daily[daily.division == weekly.division.iloc[0]].set_index("date").forecast
    week = daily.index.to_period("W-SAT").end_time.normalize()
    share = daily / daily.groupby(week).transform("sum")
    return (share * weekly.forecast.reindex(week).to_numpy()).dropna(), weekly.iloc[0]


def options(out):
    facts = json.loads((out / "discount.json").read_text())
    names = pd.read_parquet(out / "discount.parquet").class_name
    days, _ = by_day(out, names.iloc[0])
    first = pd.Timestamp(facts["last_promotion"]) + pd.Timedelta(days=1)
    return dict(classes=sorted(names), first=str(first.date()), last=str((days.index[-1] - pd.Timedelta(days=6)).date()),
                deepest=DEEPEST, events=facts["events"], test=facts["test"])


def simulate(out, class_name, start, days):
    facts = json.loads((out / "discount.json").read_text())
    item = pd.read_parquet(out / "discount.parquet").set_index("class_name").loc[class_name]
    sales, week = by_day(out, class_name)
    start = pd.Timestamp(start)
    window = sales.loc[start : start + pd.Timedelta(days=days - 1)]
    own = 1 - week.vendor_share  # vendor-shipped units don't use our stock
    before = sales.loc[: start - pd.Timedelta(days=1)].sum() / item.price * own
    left = max(0.0, week.on_hand_units - before)
    stock = left / own if own > 0 else np.inf
    demand = window.sum() / item.price  # units wanted at full price, before any stock limit
    line = curve(demand, item.price, item.cost, item.lift, facts["paid"], stock)
    return dict(class_name=class_name, start=str(start.date()), days=days, events=int(item.events), stock=int(left),
                own_share=float(own), sells_out=bool(demand >= stock), free=0 if demand >= stock else deepest_free(line), top=int(line.discount[line.sales.idxmax()]),
                curve=line.round(4).to_dict("records"))
