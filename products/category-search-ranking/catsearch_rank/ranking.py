"""Rank the child tiles of every parent page.

Signals are normalised among siblings only, because a tile competes with its
neighbours, not with the whole site. The stored contributions add up to the score.
"""
from __future__ import annotations

import pandas as pd

from .taxonomy import Taxonomy


def rank_tiles(tax: Taxonomy, signals: pd.DataFrame, cfg: dict) -> dict[int, list[dict]]:
    weights, cap = cfg["weights"], cfg["momentum_cap"]
    out: dict[int, list[dict]] = {}
    for parent, kids in sorted(tax.children.items()):
        kids = [k for k in kids if tax.nodes[k]["is_active"]]
        if not kids:
            continue
        s = signals.loc[kids]
        norm = pd.DataFrame(index=s.index)
        for name in ("sales", "orders", "visits", "ctr"):
            top = s[name].max()
            norm[name] = s[name] / top if top > 0 else 0.0
        norm["momentum"] = (s["momentum"].clip(-cap, cap) + cap) / (2 * cap)
        parts = norm * pd.Series(weights)
        score = parts.sum(axis=1)
        order = sorted(kids, key=lambda k: (-score[k], tax.nodes[k]["title"], k))
        out[parent] = [{
            "category_id": k, "title": tax.nodes[k]["title"], "rank": i, "score": round(float(score[k]), 4),
            "contributions": {n: round(float(parts.at[k, n]), 4) for n in weights},
            "signals": {"sales": round(float(s.at[k, "sales"]), 2), "orders": int(s.at[k, "orders"]),
                        "visits": int(s.at[k, "visits"]), "ctr": round(float(s.at[k, "ctr"]), 4),
                        "momentum": round(float(s.at[k, "momentum"]), 4)},
        } for i, k in enumerate(order, 1)]
    return out
