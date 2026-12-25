"""Everything a run may see, as of one cutoff date.

All later steps query only the temp tables built here, so point-in-time safety is
enforced in one place: nothing after the cutoff is ever loaded.
"""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from retail_core import db

# Online status is reconstructed from `offline_since`. Stock exists only as a snapshot on
# the as-of date, so it is applied to live runs and ignored for historical cutoffs.
_STYLE = """
create or replace temp table style as
with s as (
    select style_id, any_value(style_name) style_name, any_value(brand) brand, any_value(tier) tier,
           any_value(class_id) class_id, any_value(class_name) class_name,
           any_value(department_name) department_name, any_value(division_name) division_name,
           max(list_price) list_price, min(launch_date) launch_date, max(discontinue_date) discontinue_date
    from dim_product group by style_id
), o as (
    select style_id, min(offline_since) offline_since from dim_online_catalog group by style_id
), stock as (
    select p.style_id, sum(i.on_hand_units) dc_units
    from fact_inventory_snapshot i join dim_product p using (sku_id)
    where i.location_type = 'DC' group by p.style_id
)
select s.*, c.replenish_days is not null replenishable,
       (s.launch_date <= $cutoff and (s.discontinue_date is null or s.discontinue_date > $cutoff)
        and (o.offline_since is null or o.offline_since > $cutoff)
        and (not $use_stock or coalesce(stock.dc_units, 0) > 0)) sellable
from s join dim_class c using (class_id) left join o using (style_id) left join stock using (style_id)
"""

_HISTORY = """
create or replace temp table history as
select customer_id, order_date, style_id, sum(units) units, sum(sales) sales, count(distinct order_id) orders
from fact_order_lines
where customer_id is not null and order_date <= $cutoff
group by customer_id, order_date, style_id
"""


def prepare(cutoff: date, *, customers: list[int] | None = None) -> duckdb.DuckDBPyConnection:
    """A connection with `style` and `history` tables as they looked at `cutoff`."""
    con = db.connect()
    live = cutoff >= db.as_of_date()
    con.execute(_STYLE.replace("$cutoff", f"DATE '{cutoff}'").replace("$use_stock", str(live).lower()))
    con.execute(_HISTORY.replace("$cutoff", f"DATE '{cutoff}'"))
    if customers is not None:
        con.register("wanted", pd.DataFrame({"customer_id": customers}))
        con.execute("delete from history where customer_id not in (select customer_id from wanted)")
    return con
