"""Items that go with recent purchases, read from a style pair graph (anchor -> companion)."""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

_SQL = """
with edge as (
    select anchor_style_id, rec_style_id, confidence * ln(lift) strength
    from pairs where lift >= $min_lift and co_count >= $min_co
    qualify row_number() over (partition by anchor_style_id order by confidence * ln(lift) desc,
                               rec_style_id) <= $per_anchor
), recent as (
    select customer_id, style_id, last_date from customer_style where last_date > $since
), hit as (
    select r.customer_id, e.rec_style_id style_id, a.style_name anchor_name, r.last_date,
           e.strength / (1 + date_diff('day', r.last_date, $cutoff) / 30.0) value
    from recent r join edge e on e.anchor_style_id = r.style_id join style a on a.style_id = r.style_id
    join style b on b.style_id = e.rec_style_id and b.class_id <> a.class_id   -- a second rug doesn't go with a rug
    anti join customer_style owned on owned.customer_id = r.customer_id and owned.style_id = e.rec_style_id
)
select customer_id, style_id, 'complement' intent, max(value) raw_score,
       'Goes with the ' || arg_max(anchor_name, value) || ' you bought ' || strftime(arg_max(last_date, value), '%b %-d') reason,
       cast(null as date) due_date
from hit group by customer_id, style_id
"""


def generate(con: duckdb.DuckDBPyConnection, cutoff: date, cfg: dict, pairs: pd.DataFrame) -> pd.DataFrame:
    con.register("pairs", pairs)
    sql = (_SQL.replace("$cutoff", f"DATE '{cutoff}'")
           .replace("$since", f"(DATE '{cutoff}' - INTERVAL {int(cfg['lookback_days'])} DAY)")
           .replace("$min_lift", str(float(cfg["min_lift"]))).replace("$min_co", str(int(cfg["min_co_count"])))
           .replace("$per_anchor", str(int(cfg["pairs_per_anchor"]))))
    return con.execute(sql).df()
