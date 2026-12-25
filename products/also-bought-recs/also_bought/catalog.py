"""One row per style with everything the rules layer and the UI need.

Recommendations are made at style level (the thing a shopper browses), while
eligibility flags live at SKU level, so they are rolled up here once.
"""
from __future__ import annotations

import pandas as pd

from retail_core import db

_SQL = """
with style as (
    select style_id, any_value(style_name) style_name, any_value(brand) brand, any_value(tier) tier,
           any_value(model_number) model_number, any_value(class_id) class_id, any_value(class_name) class_name,
           any_value(department_name) department_name, any_value(division_name) division_name,
           max(list_price) list_price
    from dim_product group by style_id
), flags as (
    select style_id, bool_or(is_active) is_active, bool_or(is_online) is_online
    from dim_online_catalog group by style_id
), stock as (
    select p.style_id, sum(i.on_hand_units) dc_units
    from fact_inventory_snapshot i join dim_product p using (sku_id)
    where i.location_type = 'DC' group by p.style_id
), demand as (
    select style_id, sum(units) recent_units from fact_order_lines
    where order_date > $since and order_date <= $until group by style_id
)
select style.*, coalesce(is_active, false) is_active, coalesce(is_online, false) is_online,
       coalesce(dc_units, 0)::bigint dc_units, coalesce(recent_units, 0)::bigint recent_units
from style left join flags using (style_id) left join stock using (style_id) left join demand using (style_id)
order by style_id
"""


def load(con=None, popularity_days: int = 91, as_of=None) -> pd.DataFrame:
    """Style catalog indexed by style_id. `recent_units` (all channels) ranks bestsellers."""
    con = con or db.connect()
    until = pd.Timestamp(as_of or db.as_of_date())
    since = until - pd.Timedelta(days=popularity_days)
    sql = _SQL.replace("$since", f"DATE '{since.date()}'").replace("$until", f"DATE '{until.date()}'")
    df = con.execute(sql).df()
    return df.set_index("style_id", drop=False).rename_axis(None)


def eligible_mask(cat: pd.DataFrame) -> pd.Series:
    """Sellable on the website today: active, online and stocked in a distribution center."""
    return cat["is_active"] & cat["is_online"] & (cat["dc_units"] > 0)
