"""Customer features at the cutoff: RFM, division mix, tier history and purchase cadence."""
from __future__ import annotations

from datetime import date

import duckdb

_SQL = """
create or replace temp table customer as
select customer_id,
       date_diff('day', max(order_date), $cutoff) recency_days,
       count(distinct order_date) filter (where order_date > $since) frequency,
       round(sum(case when order_date > $since then sales else 0 end), 2) monetary,
       max(order_date) last_order_date
from history group by customer_id
having max(order_date) > $since;

create or replace temp table customer_division as
select customer_id, division_name, sum(sales) / sum(sum(sales)) over (partition by customer_id) share,
       row_number() over (partition by customer_id order by sum(sales) desc, division_name) division_rank
from history join style using (style_id) semi join customer using (customer_id)
group by customer_id, division_name;

create or replace temp table customer_style as
with days as (
    select customer_id, style_id, order_date,
           date_diff('day', lag(order_date) over (partition by customer_id, style_id order by order_date),
                     order_date) gap
    from history semi join customer using (customer_id)
)
select customer_id, style_id, count(*) purchases, max(order_date) last_date, median(gap) median_gap
from days group by customer_id, style_id;

create or replace temp table customer_class as
select customer_id, class_id, any_value(class_name) class_name,
       max(order_date) filter (where tier = 'good') last_good_date,
       bool_or(tier <> 'good') has_higher_tier
from history join style using (style_id) semi join customer using (customer_id)
group by customer_id, class_id;
"""


def build(con: duckdb.DuckDBPyConnection, cutoff: date, active_days: int) -> None:
    """Create the customer tables for members active in the `active_days` before the cutoff."""
    sql = _SQL.replace("$cutoff", f"DATE '{cutoff}'").replace(
        "$since", f"(DATE '{cutoff}' - INTERVAL {int(active_days)} DAY)")
    con.execute(sql)
