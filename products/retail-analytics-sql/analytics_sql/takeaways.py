"""The three things worth fixing this week, each sized in dollars from the reports' own data."""
from __future__ import annotations

import pandas as pd

from retail_core import db

GAP_DAYS = 90
DROP_DAYS = 42
MIN_ALLOCATED = 200     # below this a store's short rate is mostly luck


def missing_online(gaps: pd.DataFrame) -> dict:
    """Styles that sell in stores and have stock, but can't be bought online."""
    styles = gaps.groupby(["style_id", "style_name", "class_name"], as_index=False)["missed_sales"].sum()
    styles = styles.sort_values("missed_sales", ascending=False)
    return {"value": float(styles["missed_sales"].sum()), "products": len(styles), "days": GAP_DAYS,
            "top": styles.head(4)[["style_name", "class_name", "missed_sales"]].to_dict("records")}


def falling_category() -> dict:
    """The online category that lost the most dollars against last year, and whether price or volume did it."""
    d = db.query("""
        with days as (select date, date_ly from dim_calendar where date between $as_of - $days + 1 and $as_of),
        matched as (select date, 'ty' as year, date as day from days union all select date_ly, 'ly', date from days)
        select class_name, year, cast(floor(($as_of - day) / 7) as int) as weeks_ago, sum(sales) as sales, sum(units) as units
        from fact_order_lines join matched on order_date = matched.date join dim_class using (class_id)
        where channel = 'ONLINE' group by all""", {"as_of": db.as_of_date(), "days": DROP_DAYS})
    total = d.pivot_table(index="class_name", columns="year", values=["sales", "units"], aggfunc="sum", fill_value=0)
    lost = total["sales"]["ty"] - total["sales"]["ly"]
    name = lost.idxmin()
    ty, ly = total.loc[name].xs("ty", level="year"), total.loc[name].xs("ly", level="year")
    weekly = d[d["class_name"] == name].pivot(index="weeks_ago", columns="year", values="sales").fillna(0).sort_index(ascending=False)
    return {"class_name": name, "value": float(-lost[name]), "days": DROP_DAYS, "change": float(ty["sales"] / ly["sales"] - 1),
            "units_change": float(ty["units"] / ly["units"] - 1),
            "price_change": float((ty["sales"] / ty["units"]) / (ly["sales"] / ly["units"]) - 1),
            "weekly": weekly.reset_index().to_dict("records")}


def short_stores(picks: pd.DataFrame, n: int = 5) -> dict:
    """Stores that fail to find items they were asked to pick, valued at each item's current list price."""
    ty = picks[picks["vintage"] == "TY"]
    price = db.query("select sku_id, any_value(list_price) as price from dim_product group by sku_id").set_index("sku_id")["price"]
    ty = ty.assign(value=ty["short_units"] * ty["sku_id"].map(price))
    by = ty.groupby("store_id")[["allocated", "short_units", "value"]].sum().query(f"allocated >= {MIN_ALLOCATED}")
    by["rate"] = by["short_units"] / by["allocated"]
    names = db.query("select store_id, store_name from dim_store").set_index("store_id")["store_name"]
    worst = by.sort_values("rate", ascending=False).head(n)
    rest = ty[~ty["store_id"].isin(worst.index)]
    return {"value": float(worst["value"].sum()), "weeks": 8, "units": int(worst["short_units"].sum()),
            "rate": float(worst["short_units"].sum() / worst["allocated"].sum()),
            "rest_rate": float(rest["short_units"].sum() / rest["allocated"].sum()),
            "stores": [{"store_name": names[i], "rate": float(r.rate)} for i, r in zip(worst.index, worst.itertuples(), strict=True)]}


def build(gaps: pd.DataFrame, picks: pd.DataFrame) -> dict:
    return {"as_of": db.as_of_date().isoformat(), "missing_online": missing_online(gaps),
            "falling": falling_category(), "short_picks": short_stores(picks)}
