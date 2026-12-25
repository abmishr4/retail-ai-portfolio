"""Point-in-time backtest: score as of an earlier date, then see what members actually bought."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from retail_core import db

from . import engine, pairs


def run(as_of: date, cfg: dict) -> dict:
    horizon = cfg["backtest"]["horizon_days"]
    cutoff = as_of - timedelta(days=horizon)
    past = engine.score(cutoff, cfg, pairs.mine(db.connect(), cutoff, cfg["complement"]["min_co_count"]))
    bought = db.query(
        "select distinct customer_id, style_id from fact_order_lines "
        "where customer_id is not null and order_date > ? and order_date <= ?", [cutoff, as_of])
    return {"cutoff": cutoff.isoformat(), "horizon_days": horizon, **hit_rates(past.recs, past.popular, bought)}


def hit_rates(recs: pd.DataFrame, popular: list[int], bought: pd.DataFrame) -> dict:
    """Share of scored members who returned and bought at least one recommended style."""
    bought = bought[bought["customer_id"].isin(recs["customer_id"])]
    members = bought["customer_id"].nunique()
    merged = bought.merge(recs[["customer_id", "style_id", "intent"]], on=["customer_id", "style_id"])
    return {
        "members_scored": int(recs["customer_id"].nunique()),
        "members_who_returned": int(members),
        "hit_rate_at_n": round(merged["customer_id"].nunique() / members, 4),
        "popularity_baseline": round(bought[bought["style_id"].isin(popular)]["customer_id"].nunique() / members, 4),
        "hits_by_intent": {k: int(v) for k, v in merged["intent"].value_counts().items()},
    }
