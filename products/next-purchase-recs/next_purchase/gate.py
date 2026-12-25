"""Safety and affinity gate, deliberately separate from the generators.

A recommendation can be statistically strong and still be wrong to show. Every
block keeps its reason, and the first matching reason wins.
"""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

BLOCK_LABELS = {
    "not_sellable": "Not available online right now",
    "recently_bought": "Bought recently and not something you replenish",
    "kids_no_history": "Kids item, but no kids purchases on this account",
    "womens_no_history": "Womenswear, but no womenswear purchases on this account",
    "mens_no_history": "Menswear, but no menswear purchases on this account",
}


def apply(con: duckdb.DuckDBPyConnection, candidates: pd.DataFrame, cutoff: date,
          cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split candidates into (allowed, blocked with `blocked_by`)."""
    groups = pd.DataFrame([(g, d) for g, departments in cfg["sensitive_groups"].items() for d in departments],
                          columns=["grp", "department_name"])
    con.register("sensitive", groups)
    con.register("cand", candidates)
    con.execute(f"""
        create or replace temp table verdict as
        with affinity as (
            select distinct customer_id, grp from history
            join style using (style_id) join sensitive using (department_name)
        )
        select cand.*,
               case
                 when not s.sellable then 'not_sellable'
                 when not s.replenishable and owned.last_date > DATE '{cutoff}' - INTERVAL {int(cfg['recent_days'])} DAY
                      then 'recently_bought'
                 when g.grp is not null and a.customer_id is null then g.grp || '_no_history'
               end blocked_by
        from cand
        join style s using (style_id)
        left join customer_style owned on owned.customer_id = cand.customer_id and owned.style_id = cand.style_id
        left join sensitive g on g.department_name = s.department_name
        left join affinity a on a.customer_id = cand.customer_id and a.grp = g.grp
    """)
    allowed = con.execute("select * exclude (blocked_by) from verdict where blocked_by is null").df()
    blocked = con.execute("select customer_id, style_id, intent, raw_score, blocked_by from verdict "
                          "where blocked_by is not null order by customer_id, intent, style_id").df()
    return allowed, blocked
