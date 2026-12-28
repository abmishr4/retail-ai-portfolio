"""Basket co-occurrence mining, done in SQL so it scales with the order table rather than with Python."""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

_BASKETS = """
create or replace temp table basket as
with lines as (
    select order_id, style_id, any_value(class_id) class_id, sum(sales) sales
    from fact_order_lines
    where list_contains(?, channel) and order_date > ? and order_date <= ?
    group by order_id, style_id
), sized as (
    select *, count(*) over (partition by order_id) n_styles from lines
)
select order_id, style_id, class_id, sales from sized where n_styles <= ?
"""

_STYLE_PAIRS = """
with item as (select style_id, count(*) n from basket group by style_id),
pair as (
    select a.style_id anchor_style_id, b.style_id rec_style_id, count(*) co_count
    from basket a join basket b on a.order_id = b.order_id and a.style_id <> b.style_id
    group by all having count(*) >= ?
)
select anchor_style_id, rec_style_id, co_count,
       co_count / total.n::double support,
       co_count / a.n::double confidence,
       (co_count / a.n::double) / (b.n / total.n::double) lift
from pair
join item a on a.style_id = anchor_style_id
join item b on b.style_id = rec_style_id
cross join (select count(distinct order_id) n from basket) total
order by anchor_style_id, rec_style_id
"""

# Class pairs count orders, not style combinations. A class "goes with itself" only when an
# order holds two different styles of it.
_CLASS_PAIRS = """
with oc as (select order_id, class_id, count(*) n from basket group by all),
item as (select class_id, count(*) n from oc group by class_id),
pair as (
    select a.class_id anchor_class_id, b.class_id rec_class_id, count(*) co_count
    from oc a join oc b on a.order_id = b.order_id and (a.class_id <> b.class_id or a.n > 1)
    group by all
)
select anchor_class_id, rec_class_id, co_count,
       (co_count / a.n::double) / (b.n / total.n::double) class_lift
from pair
join item a on a.class_id = anchor_class_id
join item b on b.class_id = rec_class_id
cross join (select count(distinct order_id) n from basket) total
order by anchor_class_id, rec_class_id
"""


def mine(con: duckdb.DuckDBPyConnection, start: date, end: date, max_basket: int,
         min_co_count: int, channels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(style pairs, class pairs) from orders placed through `channels` in (start, end]."""
    con.execute(_BASKETS, [channels, start, end, max_basket])
    return con.execute(_STYLE_PAIRS, [min_co_count]).df(), con.execute(_CLASS_PAIRS).df()
