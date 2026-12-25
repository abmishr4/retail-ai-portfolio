import pandas as pd

from retail_core import db, formatting

from .class_split import with_stock
from .pipeline import OUT


def summarize(weekly):
    rows, excluded = [], []
    for name, g in weekly.sort_values("week_end").groupby("class_name"):
        if g.week_end.nunique() != 8 or len(g) != 8:
            raise ValueError(f"Incomplete eight-week forecast for {name}")
        first = g.iloc[0]
        cumulative = g.stock_units.cumsum()
        total = cumulative.iloc[-1]
        if total < 1:
            excluded.append(name)
            continue
        stock = first.on_hand_units
        hit = g[cumulative >= stock]
        supply = 8 * stock / total
        end = None
        if not hit.empty:
            week = hit.iloc[0]
            end = week.week_end.date().isoformat()
            supply = 9 - len(hit) - (cumulative.loc[week.name] - stock) / week.stock_units
        rows.append(
            dict(
                class_name=name,
                weeks_supply=float(supply),
                week_end=end,
                on_hand_units=int(stock),
                vendor_share=float(first.vendor_share),
                risk=float(max(0, total - stock) * first.aur),
                weekly_risk=float(max(0, total - first.weekly_units) * first.aur),
            )
        )
    rows.sort(key=lambda r: r["weeks_supply"])
    risk = sum(r["risk"] for r in rows)
    amount = f"${formatting.count(round(risk / 1000))}K" if risk >= 1000 else formatting.money(risk)
    return dict(
        weeks=8,
        risk=risk,
        highlight=amount if risk else "Stock covers",
        headline="of sales could run out of stock." if risk else "eight weeks of forecast demand.",
        weekly_risk=sum(r["weekly_risk"] for r in rows),
        count=sum(r["week_end"] is not None for r in rows),
        classes=rows,
        excluded=excluded,
    )


def reorder():
    weekly = with_stock(pd.read_parquet(OUT / "class_weekly.parquet"))
    check = db.query(
        """select class_name,on_hand_units weekly_units
        from fact_inventory_weekly join dim_class using(class_id)
        where week_end=(select max(week_end) from fact_inventory_weekly where week_end<=?)""",
        [db.as_of_date()],
    )
    weekly = weekly.merge(check, on="class_name", how="left", validate="many_to_one")
    if weekly.weekly_units.isna().any():
        raise ValueError("Incomplete weekly sensitivity data")
    return summarize(weekly)
