import pandas as pd

from retail_core import db


def split(daily):
    classes = db.query(
        """with recent as (
    select class_id,sum(sales) recent,sum(sales)/sum(units) aur
    from fact_order_lines where order_date between $d-55 and $d group by class_id),
    weeks as (select distinct week_end,fiscal_year,fiscal_week from dim_calendar
    where date between $d+1 and $d+56),
    prior as (select class_id,week_end+364 week_end,sum(sales) ly
    from fact_order_lines join dim_calendar on order_date=date
    where order_date between $d-419 and $d-308 group by class_id,week_end)
    select division_name division,class_name,week_end,recent,aur,ly,
    plan_total_sales as planned, recent*ly/
    (select sum(p.ly) from prior p where p.class_id=c.class_id and p.week_end<=$d) weight
    from dim_class c cross join weeks join recent using(class_id)
    join prior using(class_id,week_end)
    left join fact_plan using(class_id,fiscal_year,fiscal_week)""",
        {"d": db.as_of_date()},
    )
    daily = daily.copy()
    daily["week_end"] = daily.date.dt.to_period("W-SAT").dt.end_time.dt.normalize()
    keys = ["division", "week_end"]
    classes["week_end"] = pd.to_datetime(classes.week_end)
    r = classes.merge(daily.groupby(keys).forecast.sum().rename("total"), on=keys)
    r["forecast"] = r.total * r.weight / r.groupby(keys).weight.transform("sum")
    r = with_stock(r)
    r["peak"] = r.forecast > 1.25 * r.recent / 8
    return r.drop(columns=["weight", "total"]).sort_values(["week_end", "forecast"], ascending=[True, False])


def with_stock(frame):
    # Refresh legacy extracts too, so the API never trusts embedded weekly stock.
    stock = db.query(
        """
        with snapshot as (
            select class_id, sum(on_hand_units) on_hand_units
            from fact_inventory_snapshot join dim_product using(sku_id) group by class_id
        ), mix as (
            select class_id, sum(case when fulfillment_type='DROP_SHIP' then units else 0 end)
                / sum(units) vendor_share
            from fact_order_lines where order_date between $d-55 and $d group by class_id
        )
        select class_name, snapshot.on_hand_units, vendor_share
        from dim_class left join snapshot using(class_id) left join mix using(class_id)
    """,
        {"d": db.as_of_date()},
    )
    if stock.isna().any().any() or set(frame.class_name) != set(stock.class_name):
        raise ValueError("Incomplete class inventory, demand mix or forecast")
    result = frame.drop(columns=["on_hand_units", "vendor_share"], errors="ignore").merge(
        stock, on="class_name", how="left", validate="many_to_one"
    )
    result["stock_units"] = result.forecast / result.aur * (1 - result.vendor_share)
    result["weeks_supply"] = result.on_hand_units / result.stock_units.where(result.stock_units > 0)
    return result
