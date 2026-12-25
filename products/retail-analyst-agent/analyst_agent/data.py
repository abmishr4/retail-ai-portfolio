"""Analyst data access.

The agent keeps its own DuckDB connection with one denormalized `lines` table
(order lines + product hierarchy + geography + marketing channel), built once
at first use. Every analytical query is a fixed, parameterized template; user
text never becomes SQL.
"""
from __future__ import annotations

import threading
from functools import lru_cache

import duckdb
import pandas as pd

from retail_core import db

_lock = threading.Lock()
_con: duckdb.DuckDBPyConnection | None = None

BUILD_SQL = """
create table lines as
select l.line_id, l.order_id, l.order_date, l.channel, l.store_id, l.customer_id,
       l.units, l.sales, l.cost, l.list_price, l.unit_price, l.price_type, l.fulfillment_type,
       p.division_name as division, p.department_name as department, p.class_name as class,
       p.brand, p.tier, p.style_id,
       coalesce(s.region, c.region, 'Unknown') as region,
       coalesce(s.dma, c.dma, 'Unknown') as dma,
       s.store_name,
       o.marketing_channel,
       c.loyalty_tier
from fact_order_lines l
join dim_product p using (sku_id)
left join dim_store s on s.store_id = l.store_id
left join dim_customer c on c.customer_id = l.customer_id
left join fact_orders o using (order_id);

-- Shipment lines carry the same product columns; geography is where the units shipped from.
create table ship as
select l.order_date, l.channel, l.division, l.department, l.class, l.brand, l.tier, l.price_type,
       l.marketing_channel, l.loyalty_tier, sh.fulfillment_type,
       sh.allocated_units, sh.fulfilled_units, sh.short_units, sh.ship_node < 900 as is_store,
       coalesce(s.store_name, 'DC / vendor') as store_name,
       coalesce(s.region, 'DC / vendor') as region, coalesce(s.dma, 'DC / vendor') as dma
from fact_shipment_lines sh
join lines l using (line_id)
left join dim_store s on s.store_id = sh.ship_node;

create view traffic as select * from fact_web_traffic;
"""


def con() -> duckdb.DuckDBPyConnection:
    global _con
    with _lock:
        if _con is None:
            c = db.connect()
            c.execute(BUILD_SQL)
            _con = c
        return _con.cursor()


def q(sql: str, params: list | None = None) -> pd.DataFrame:
    return con().execute(sql, params or []).df()


@lru_cache(maxsize=1)
def catalog() -> dict[str, list[str]]:
    """Known values for every filterable dimension (used by the entity resolver)."""
    c = con()
    vals = {}
    for dim, sql in {
        "division": "select distinct division_name from dim_class",
        "department": "select distinct department_name from dim_class",
        "class": "select distinct class_name from dim_class",
        "region": "select distinct region from dim_store",
        "dma": "select distinct dma from dim_store",
        "store": "select distinct store_name from dim_store",
        "brand": "select distinct brand from dim_product",
        "marketing_channel": "select distinct marketing_channel from fact_web_traffic",
    }.items():
        vals[dim] = sorted(r[0] for r in c.execute(sql).fetchall())
    vals["channel"] = ["ONLINE", "STORE"]
    vals["price_type"] = ["REGULAR", "PROMO", "CLEARANCE"]
    vals["fulfillment_type"] = ["IN_STORE", "SHIP_TO_HOME", "BOPIS", "SHIP_FROM_STORE", "DROP_SHIP"]
    vals["loyalty_tier"] = ["Member", "Plus"]
    vals["tier"] = ["good", "better", "best"]
    return vals


@lru_cache(maxsize=1)
def hierarchy() -> pd.DataFrame:
    return q("select division_name division, department_name department, class_name class from dim_class")


def events_in(start, end) -> list[dict]:
    import json
    evs = json.loads((db.data_dir() / "external_events.json").read_text())
    s, e = str(start), str(end)
    return [x for x in evs if x["start"] <= e and x["end"] >= s]
