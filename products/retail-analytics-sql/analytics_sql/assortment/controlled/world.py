"""The fictional identities the simulation borrows: products, stores and promotion dates. No transaction, stock, catalog
or evaluation table is read, so nothing that happened in the frozen retailer can leak in or be calibrated to."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from retail_core import db


@dataclass(frozen=True)
class World:
    as_of: pd.Timestamp
    products: pd.DataFrame     # in class, style and SKU order
    stores: pd.DataFrame
    promotions: pd.DataFrame


def load_world() -> World:
    return World(
        pd.Timestamp(db.as_of_date()),
        db.query("""select sku_id, style_id, class_id, department_id, division_id, class_name, department_name, division_name, color, size, tier,
                    list_price, season_profile, drop_ship, launch_date::timestamp launch_date, discontinue_date::timestamp discontinue_date
                    from dim_product order by class_id, style_id, sku_id"""),
        db.query("""select store_id, dma, region, dc_zone, size_tier, ship_from_store, open_date::timestamp open_date, close_date::timestamp close_date
                    from dim_store order by store_id"""),
        # The table also holds the lift planted in the frozen sales. That is an answer key, so it is left out.
        db.query("""select scope, scope_value, start_date::timestamp start_date, end_date::timestamp end_date, discount_pct
                    from dim_promotion order by promo_id"""))
