import pandas as pd

from retail_core import db


def split(daily):
    classes = db.query(
        """with recent as (
    select class_id,sum(sales) recent,sum(sales)/sum(units) aur
    from fact_order_lines where order_date between $d-55 and $d group by class_id),
    weeks as (select distinct week_end,fiscal_year,fiscal_week from dim_calendar
    where date between $d+1 and $d+28),
    prior as (select class_id,week_end+364 week_end,sum(sales) ly
    from fact_order_lines join dim_calendar on order_date=date
    where order_date between $d-419 and $d-336 group by class_id,week_end),
    inventory as (select class_id,on_hand_units from fact_inventory_weekly
    where week_end=(select max(week_end) from fact_inventory_weekly where week_end<=$d))
    select division_name division,class_name,week_end,recent,aur,ly,
    plan_total_sales as planned,on_hand_units, recent*ly/
    (select sum(p.ly) from prior p where p.class_id=c.class_id and p.week_end<=$d) weight
    from dim_class c cross join weeks join recent using(class_id)
    join prior using(class_id,week_end) join inventory using(class_id)
    left join fact_plan using(class_id,fiscal_year,fiscal_week)""",
        {"d": db.as_of_date()},
    )
    daily = daily.copy()
    daily["week_end"] = daily.date.dt.to_period("W-SAT").dt.end_time.dt.normalize()
    keys = ["division", "week_end"]
    classes["week_end"] = pd.to_datetime(classes.week_end)
    r = classes.merge(daily.groupby(keys).forecast.sum().rename("total"), on=keys)
    r["forecast"] = r.total * r.weight / r.groupby(keys).weight.transform("sum")
    r["weeks_supply"] = r.on_hand_units * r.aur / r.forecast
    r["peak"] = r.forecast > 1.25 * r.recent / 8
    return r.drop(columns=["weight", "total"]).sort_values(["week_end", "forecast"], ascending=[True, False])
