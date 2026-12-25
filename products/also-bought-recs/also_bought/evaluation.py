"""Offline evaluation that needs no answer key: predict the rest of later baskets.

Pairs are mined up to a cutoff and judged on online orders after it. The baseline
shows everybody the same bestsellers, which is what a model has to beat.
"""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd


def holdout_hit_rate(con: duckdb.DuckDBPyConnection, recs: pd.DataFrame, baseline: list[int],
                     cutoff: date, end: date, n: int, head_size: int = 50) -> dict:
    """Share of (order, anchor) cases where another item of that order was in the anchor's top N.

    Reported twice: over all companion items, and over the long tail only (companions outside
    the `head_size` bestsellers), where showing everyone the same list cannot help."""
    lines = con.execute(
        "select distinct order_id, style_id from fact_order_lines "
        "where channel = 'ONLINE' and order_date > ? and order_date <= ?", [cutoff, end]).df()
    pairs = lines.merge(lines, on="order_id", suffixes=("_a", "_b"))
    pairs = pairs[pairs["style_id_a"] != pairs["style_id_b"]]
    pairs = pairs[pairs["style_id_a"].isin(recs["anchor_style_id"])]
    model = pd.MultiIndex.from_frame(recs[["anchor_style_id", "rec_style_id"]])

    def rates(p: pd.DataFrame) -> tuple[int, float, float]:
        keys = pd.MultiIndex.from_arrays([p["style_id_a"], p["style_id_b"]])
        cases = [p["order_id"], p["style_id_a"]]
        ours = pd.Series(keys.isin(model), index=p.index).groupby(cases).any()
        base = p["style_id_b"].isin(baseline[:n]).groupby(cases).any()
        return int(len(ours)), round(float(ours.mean()), 4), round(float(base.mean()), 4)

    cases, hit, base = rates(pairs)
    tail_cases, tail_hit, _ = rates(pairs[~pairs["style_id_b"].isin(baseline[:head_size])])
    return {"cutoff": cutoff.isoformat(), "cases": cases, "hit_rate_at_n": hit, "bestseller_baseline": base,
            # A global bestseller list cannot contain these by construction, so it has no baseline here.
            "long_tail": {"cases": tail_cases, "hit_rate_at_n": tail_hit, "head_size": head_size}}
