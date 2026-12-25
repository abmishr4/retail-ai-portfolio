"""Decision policy: turn four incomparable score lists into one ranked, deduplicated slate.

1. A style is kept once, under its most specific intent.
2. Scores are normalised within (customer, intent).
3. Each intent gets a quota of guaranteed slots; unused slots go to whatever scores best next.
"""
from __future__ import annotations

import duckdb
import pandas as pd

PRIORITY = {"buy_again": 0, "upgrade": 1, "complement": 2, "discover": 3}


def decide(con: duckdb.DuckDBPyConnection, allowed: pd.DataFrame, cfg: dict, top_n: int) -> pd.DataFrame:
    rules = pd.DataFrame([(i, PRIORITY[i], cfg["quotas"][i], cfg["intent_weight"][i]) for i in PRIORITY],
                         columns=["intent", "priority", "quota", "weight"])
    con.register("rules", rules)
    con.register("allowed", allowed)
    return con.execute(f"""
        with one as (
            select allowed.*, priority, quota, weight from allowed join rules using (intent)
            qualify row_number() over (partition by customer_id, style_id order by priority) = 1
        ), normed as (
            select *, raw_score / nullif(max(raw_score) over w, 0) norm,
                   row_number() over (partition by customer_id, intent order by raw_score desc, style_id) place
            from one window w as (partition by customer_id, intent)
        ), slate as (
            select customer_id, style_id, intent, weight * coalesce(norm, 0) score, reason, due_date,
                   place > quota overflow
            from normed
            qualify row_number() over (partition by customer_id
                                       order by (place > quota), weight * coalesce(norm, 0) desc, style_id) <= {int(top_n)}
        )
        select customer_id,
               row_number() over (partition by customer_id order by score desc, overflow, style_id) "rank",
               style_id, intent, round(score, 4) score, reason, due_date
        from slate order by customer_id, "rank"
    """).df()
