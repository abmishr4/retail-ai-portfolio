"""Minimal style pair graph, for when the also-bought table cannot be used.

Two cases: that pipeline has not run yet, or we are backtesting. Its pairs are
mined up to the as-of date, so using them at an earlier cutoff would leak the future.
"""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

_SQL = """
with basket as (
    select distinct order_id, style_id from fact_order_lines
    where channel = 'ONLINE' and order_date <= DATE '$cutoff'
    qualify count(distinct style_id) over (partition by order_id) <= 30
), item as (select style_id, count(*) n from basket group by style_id),
pair as (
    select a.style_id anchor_style_id, b.style_id rec_style_id, count(*) co_count
    from basket a join basket b on a.order_id = b.order_id and a.style_id <> b.style_id
    group by all having count(*) >= $min_co
)
select anchor_style_id, rec_style_id, co_count, co_count / a.n::double confidence,
       (co_count / a.n::double) / (b.n / total.n::double) lift
from pair join item a on a.style_id = anchor_style_id join item b on b.style_id = rec_style_id
cross join (select count(distinct order_id) n from basket) total
"""


def mine(con: duckdb.DuckDBPyConnection, cutoff: date, min_co_count: int = 3) -> pd.DataFrame:
    return con.execute(_SQL.replace("$cutoff", str(cutoff)).replace("$min_co", str(int(min_co_count)))).df()
