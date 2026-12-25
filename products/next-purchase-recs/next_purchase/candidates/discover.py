"""Popular items the member has not bought: from their divisions first, then store-wide as backfill."""
from __future__ import annotations

import duckdb
import pandas as pd

_SQL = """
with ranked as (
    select style_id, division_name, units / max(units) over () pop,
           row_number() over (partition by division_name order by units desc, style_id) in_division,
           row_number() over (order by units desc, style_id) overall
    from style join popularity using (style_id) where sellable
), mine as (
    select d.customer_id, r.style_id, r.pop * (0.5 + d.share) value,
           'Popular in ' || r.division_name || ', a division you shop' reason
    from customer_division d join ranked r using (division_name)
    where d.division_rank <= 2 and r.in_division <= $per_division
    union all
    select c.customer_id, r.style_id, r.pop * 0.5 value, 'Popular with members right now' reason
    from customer c cross join ranked r where r.overall <= $overall
)
select customer_id, style_id, 'discover' intent, max(value) raw_score, arg_max(reason, value) reason,
       cast(null as date) due_date
from mine anti join customer_style using (customer_id, style_id)
group by customer_id, style_id
"""


def generate(con: duckdb.DuckDBPyConnection, cfg: dict) -> pd.DataFrame:
    sql = _SQL.replace("$per_division", str(int(cfg["per_division"]))).replace("$overall", str(int(cfg["overall"])))
    return con.execute(sql).df()
