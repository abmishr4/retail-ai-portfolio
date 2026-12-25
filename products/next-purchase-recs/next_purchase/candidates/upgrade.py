"""Good -> better/best: the member bought the entry tier of a durable class and nothing above it."""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

_SQL = """
with target as (
    select customer_id, class_id, class_name, last_good_date
    from customer_class where not has_higher_tier and last_good_date > $since and last_good_date <= $until
), ladder as (
    select class_id, style_id, tier,
           row_number() over (partition by class_id order by coalesce(units, 0) desc, style_id) place
    from style left join popularity using (style_id)
    where tier <> 'good' and not replenishable and sellable
)
select customer_id, style_id, 'upgrade' intent,
       -- newest entry-tier purchase first; within a class, the most popular step up first
       1.0 / (1 + date_diff('day', last_good_date, $cutoff) / 60.0) / (1 + 0.6 * (place - 1)) raw_score,
       'A step up (' || tier || ' tier) from the ' || lower(class_name) || ' you bought '
         || strftime(last_good_date, '%b %-d') reason,
       cast(null as date) due_date
from target join ladder using (class_id)
where place <= $per_class
"""


def generate(con: duckdb.DuckDBPyConnection, cutoff: date, cfg: dict) -> pd.DataFrame:
    sql = (_SQL.replace("$cutoff", f"DATE '{cutoff}'")
           .replace("$since", f"(DATE '{cutoff}' - INTERVAL {int(cfg['lookback_days'])} DAY)")
           .replace("$until", f"(DATE '{cutoff}' - INTERVAL {int(cfg['min_days'])} DAY)")
           .replace("$per_class", str(int(cfg["styles_per_class"]))))
    return con.execute(sql).df()
