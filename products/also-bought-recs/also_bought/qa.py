"""Publish gates. A run that fails any check never replaces the live tables."""
from __future__ import annotations

import pandas as pd


def run_checks(recs: pd.DataFrame, cat: pd.DataFrame, anchors: list[int], cfg: dict) -> dict[str, bool]:
    n = cfg["rules"]["n_recs"]
    shown = cat.loc[recs["rec_style_id"]]
    anchor_price = cat.loc[recs["anchor_style_id"], "list_price"].to_numpy()
    over = shown["list_price"].to_numpy() > anchor_price * cfg["rules"]["price_ceiling_ratio"]
    sizes = recs.groupby("anchor_style_id").size()
    bundle = recs.section == "bundle"
    same = shown.class_id.to_numpy() == cat.loc[recs.anchor_style_id].class_id.to_numpy()
    return {
        "separate_similar": bool(((recs.section == "similar") == same).all()),
        "bundle_first": bool((recs.loc[bundle, "rank"] <= cfg["rules"]["bundle_size"]).all()),
        "bundle_evidence": not bool((bundle & (recs.strategy == "fallback_bestseller")).any()),
        "every_anchor_covered": set(sizes.index) == set(anchors),
        "exactly_n_per_anchor": bool((sizes == n).all()),
        "no_self_recommendations": bool((recs["anchor_style_id"] != recs["rec_style_id"]).all()),
        "no_duplicates": not recs.duplicated(["anchor_style_id", "rec_style_id"]).any(),
        "all_sellable": bool((shown["is_active"] & shown["is_online"] & (shown["dc_units"] > 0)).all()),
        "price_exceptions_labelled": bool((over == recs["price_relaxed"].to_numpy()).all()),
    }
