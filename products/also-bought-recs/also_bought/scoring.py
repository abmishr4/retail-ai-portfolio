"""Turn raw pair statistics into one comparable score per (anchor, candidate).

Each signal is normalised within the anchor: a slow seller's best partner should
score as high as a bestseller's best partner. Counts and lift are log scaled so a
single huge value cannot flatten the rest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def score_pairs(pairs: pd.DataFrame, class_pairs: pd.DataFrame, style_class: pd.Series, cfg: dict) -> pd.DataFrame:
    """Add class_affinity and score columns. Sorted by anchor, then score (best first)."""
    out = pairs.copy()
    affinity = class_affinity(class_pairs)
    keys = pd.MultiIndex.from_arrays([out["anchor_style_id"].map(style_class), out["rec_style_id"].map(style_class)])
    out["class_affinity"] = affinity.reindex(keys).fillna(0.0).to_numpy()

    expected = out["co_count"] / out["lift"]
    prior = cfg["prior_orders"]
    out["adjusted_lift"] = (out["co_count"] + prior) / (expected + prior)
    log_lift = np.log(out["adjusted_lift"].clip(lower=1.0))
    log_co = np.log1p(out["co_count"])
    anchor = out["anchor_style_id"]

    def norm(s: pd.Series) -> pd.Series:
        top = s.groupby(anchor).transform("max")
        return (s / top.where(top > 0)).fillna(0.0)

    out["score"] = (cfg["weight_lift"] * norm(log_lift)
                    + cfg["weight_confidence"] * norm(out["confidence"])
                    + cfg["weight_co_count"] * norm(log_co)
                    + cfg["weight_class_prior"] * out["class_affinity"]).round(6)
    return out.sort_values(["anchor_style_id", "score", "rec_style_id"],
                           ascending=[True, False, True], ignore_index=True)


def class_affinity(class_pairs: pd.DataFrame) -> pd.Series:
    """Learned class prior in [0, 1]: log class lift relative to the anchor class's strongest one."""
    strength = np.log(class_pairs["class_lift"].clip(lower=1.0))
    top = strength.groupby(class_pairs["anchor_class_id"]).transform("max")
    values = (strength / top.where(top > 0)).fillna(0.0)
    index = pd.MultiIndex.from_frame(class_pairs[["anchor_class_id", "rec_class_id"]])
    return pd.Series(values.to_numpy(), index=index)
