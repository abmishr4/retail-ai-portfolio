"""Reason codes graded by the evidence actually behind a row: never claim more than the data shows."""
from __future__ import annotations

from retail_core.formatting import count

from .rules import Candidate


def reason_for(c: Candidate, anchor: dict, item: dict, cfg: dict) -> str:
    if c.strategy == "co_purchase":
        if c.co_count >= cfg["frequent_min_orders"]:
            text = f"Frequently bought together, {count(c.co_count)} orders"
        elif c.co_count >= cfg["often_min_orders"]:
            text = f"Often bought with this item, {count(c.co_count)} orders"
        else:
            text = f"Also bought together in {count(c.co_count)} orders"
    elif c.strategy == "class_affinity":
        text = f"Class match based on {anchor['class_name']} and {item['class_name']} orders"
    else:
        text = f"{item['class_name']} bestseller"
    return text + (" (above the usual price range)" if c.price_relaxed else "")
