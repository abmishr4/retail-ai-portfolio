"""One point-in-time scoring run: features -> candidates -> gate -> policy."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from . import data, features, gate, policy
from .candidates import buy_again, complement, discover, upgrade


@dataclass
class Run:
    recs: pd.DataFrame
    blocked: pd.DataFrame
    customers: pd.DataFrame
    popular: list[int]     # the store-wide bestseller list at the cutoff (the baseline)


def score(cutoff: date, cfg: dict, pairs: pd.DataFrame, *, customers: list[int] | None = None) -> Run:
    """Recommend for every member active at `cutoff`, using nothing after it."""
    con = data.prepare(cutoff, customers=customers)
    features.build(con, cutoff, cfg["population"]["active_days"])
    # Popularity uses the whole population even when only some members are being scored.
    days = int(cfg["discover"]["popularity_days"])
    con.execute(f"""create or replace temp table popularity as
        select style_id, sum(units) units from fact_order_lines
        where order_date <= DATE '{cutoff}' and order_date > DATE '{cutoff}' - INTERVAL {days} DAY
        group by style_id""")

    candidates = pd.concat([
        buy_again.generate(con, cutoff, cfg["buy_again"]),
        complement.generate(con, cutoff, cfg["complement"], pairs),
        upgrade.generate(con, cutoff, cfg["upgrade"]),
        discover.generate(con, cfg["discover"]),
    ], ignore_index=True)
    allowed, blocked = gate.apply(con, candidates, cutoff, cfg["gate"])
    recs = policy.decide(con, allowed, cfg["policy"], cfg["output"]["top_n"])

    members = con.execute("""
        select c.*, string_agg(d.division_name || ':' || round(d.share, 3), '|' order by d.division_rank) division_mix,
               count(d.division_name) divisions
        from customer c join customer_division d using (customer_id) group by all order by c.customer_id""").df()
    popular = con.execute("select style_id from popularity join style using (style_id) where sellable "
                          "order by units desc, style_id limit ?", [cfg["output"]["top_n"]]).df()["style_id"].tolist()
    return Run(recs, blocked, members, popular)
