"""The frozen tables the prototype reads. Read-only: nothing here writes, and evaluation truth is never opened."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from retail_core import db

from .contracts import HORIZON, MAX_LOOKBACK


@dataclass(frozen=True)
class Sources:
    as_of: pd.Timestamp
    products: pd.DataFrame       # sku_id, style_id, class_id, season_profile, drop_ship, launch_date, discontinue_date
    stores: pd.DataFrame         # store_id, region, dc_zone, open_date, close_date
    catalog: pd.DataFrame        # sku_id, is_active, is_online, offline_since
    snapshot: pd.DataFrame       # sku_id, location_id, units, is_dc
    consumption: pd.DataFrame    # day, sku_id, location_id, kind (sale, fulfilled, dc_online), units, clearance_units
    online_orders: pd.DataFrame  # day, sku_id: every day a SKU was ordered online


def load_sources() -> Sources:
    """Always the whole horizon plus the trailing measures at its start, whatever window is asked for later."""
    as_of = db.as_of_date()
    back = {"as_of": as_of, "back": HORIZON + MAX_LOOKBACK}
    return Sources(
        pd.Timestamp(as_of),
        db.query("""select sku_id, style_id, class_id, season_profile, drop_ship, launch_date::timestamp launch_date,
                    discontinue_date::timestamp discontinue_date from dim_product order by sku_id"""),
        db.query("""select store_id, region, dc_zone, open_date::timestamp open_date, close_date::timestamp close_date
                    from dim_store order by store_id"""),
        db.query("""select sku_id, is_active, is_online, offline_since::timestamp offline_since
                    from dim_online_catalog order by sku_id"""),
        db.query("""select sku_id, location_id, on_hand_units units, location_type = 'DC' is_dc
                    from fact_inventory_snapshot order by sku_id, location_id"""),
        # Stock is committed on the order date. Short-picked units never left the shelf, so they are not consumed.
        db.query("""
            select order_date::timestamp as day, sku_id, store_id::bigint location_id, 'sale' kind, sum(units)::bigint units,
                   sum(case when price_type = 'CLEARANCE' then units else 0 end)::bigint clearance_units
            from fact_order_lines where channel = 'STORE' and order_date between $as_of - $back::int and $as_of group by all
            union all
            select order_date::timestamp, sku_id, ship_node::bigint, case when ship_node < 900 then 'fulfilled' else 'dc_online' end,
                   sum(fulfilled_units)::bigint, 0::bigint
            from fact_shipment_lines where ship_node <> 950 and fulfilled_units > 0
                 and order_date between $as_of - $back::int and $as_of group by all
            order by 1 desc, 2, 3, 4""", back),
        db.query("""select distinct order_date::timestamp as day, sku_id from fact_order_lines
                    where channel = 'ONLINE' and order_date between $as_of - $back::int and $as_of order by 2, 1""", back))
