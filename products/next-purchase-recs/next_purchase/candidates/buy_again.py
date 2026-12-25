"""Replenishment: something bought repeatedly, timed by the member's own cadence."""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

_SQL = """
with due as (
    select customer_id, style_id, purchases, last_date, greatest(median_gap, 7) cycle,
           last_date + cast(round(greatest(median_gap, 7)) as integer) due_date
    from customer_style where purchases >= $min_purchases
), scored as (
    select *, date_diff('day', $cutoff, due_date) days_to_due from due
)
select customer_id, style_id, 'buy_again' intent,
       (1 - 1 / (1 + purchases)) / (1 + abs(days_to_due) / cycle) raw_score,
       'You buy this about every ' || cast(round(cycle) as integer) || ' days; '
         || case when days_to_due < 0 then 'it was due ' else 'next due ' end
         || case when year(due_date) = year($cutoff) then strftime(due_date, '%b %-d') else strftime(due_date, '%b %-d, %Y') end reason,
       due_date
from scored join style using (style_id)
-- A durable item only counts as a habit with three or more purchases on a short cycle.
where (replenishable or (purchases >= 3 and cycle <= $durable_cycle)) and -days_to_due <= $lapsed * cycle
  and days_to_due <= $ahead
"""


def generate(con: duckdb.DuckDBPyConnection, cutoff: date, cfg: dict) -> pd.DataFrame:
    sql = (_SQL.replace("$cutoff", f"DATE '{cutoff}'").replace("$min_purchases", str(int(cfg["min_purchases"])))
           .replace("$lapsed", str(float(cfg["lapsed_after_intervals"])))
           .replace("$ahead", str(int(cfg["max_days_ahead"])))
           .replace("$durable_cycle", str(int(cfg["durable_max_cycle_days"]))))
    return con.execute(sql).df()
