"""Demand and traffic signals per category, current window against the one before."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from retail_core import db

from .taxonomy import Taxonomy


def roll_up(order_lines: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Sales and distinct orders per category from (order_id, class_id, sales) rows.

    `membership` holds each (category, leaf class) once, so a leaf reachable by two paths
    is counted once; an order spanning two leaves of one category is still one order.
    """
    joined = order_lines.merge(membership.drop_duplicates(), on="class_id")
    return joined.groupby("category_id").agg(sales=("sales", "sum"), orders=("order_id", "nunique"))


def build(tax: Taxonomy, as_of: date, window_weeks: int) -> pd.DataFrame:
    """One row per category: sales, orders, visits, clicks, ctr, prior_sales, momentum."""
    days = 7 * window_weeks
    start, prior_start = as_of - timedelta(days=days), as_of - timedelta(days=2 * days)
    lines = db.query(
        "select order_id, class_id, order_date > ? current, sum(sales) sales from fact_order_lines "
        "where channel = 'ONLINE' and order_date > ? and order_date <= ? group by all",
        [start, prior_start, as_of])
    membership = tax.membership()
    now = roll_up(lines[lines["current"]], membership)
    before = roll_up(lines[~lines["current"]], membership)
    traffic = db.query(
        "select category_id, sum(visits) visits, sum(product_clicks) clicks from fact_category_traffic "
        "where week_end > ? and week_end <= ? group by category_id", [start, as_of]).set_index("category_id")

    out = pd.DataFrame(index=pd.Index(sorted(tax.nodes), name="category_id"))
    out = out.join(now).join(before["sales"].rename("prior_sales")).join(traffic).fillna(0.0)
    out["ctr"] = (out["clicks"] / out["visits"].where(out["visits"] > 0)).fillna(0.0)
    out["momentum"] = (out["sales"] / out["prior_sales"].where(out["prior_sales"] > 0) - 1).fillna(0.0)
    return out
