"""The business-rules layer: what may be shown, independent of how it was scored.

It takes ranked candidates and returns the chosen list plus an audit trail of
what it removed and why, so a merchant can challenge any decision.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

BLOCK_LABELS = {
    "inactive": "Discontinued or not yet launched",
    "offline": "Not sold online right now",
    "out_of_stock": "No distribution-center stock",
    "price_ceiling": "Above the price ceiling for this item",
    "near_duplicate": "Near-duplicate of this item",
    "class_cap": "Too many from this item's own category",
}


@dataclass
class Candidate:
    style_id: int
    score: float
    strategy: str
    co_count: int = 0
    confidence: float | None = None
    lift: float | None = None
    price_relaxed: bool = False


@dataclass
class Selection:
    anchor: dict
    catalog: dict[int, dict]
    rules: dict
    chosen: list[Candidate] = field(default_factory=list)
    blocked: list[tuple[Candidate, str]] = field(default_factory=list)
    _seen: set = field(default_factory=set)
    _brands: Counter = field(default_factory=Counter)
    _same_class: int = 0

    @property
    def open_slots(self) -> int:
        return self.rules["n_recs"] - len(self.chosen)

    def block_reason(self, c: Candidate, check_price: bool = True) -> str | None:
        a, b = self.anchor, self.catalog[c.style_id]
        if not b["is_active"]:
            return "inactive"
        if not b["is_online"]:
            return "offline"
        if b["dc_units"] <= 0:
            return "out_of_stock"
        if check_price and b["list_price"] > a["list_price"] * self.rules["price_ceiling_ratio"]:
            return "price_ceiling"
        if is_near_duplicate(a, b):
            return "near_duplicate"
        if b["class_id"] == a["class_id"] and self._same_class >= self.rules["max_same_class"]:
            return "class_cap"
        return None

    def add(self, candidates: list[Candidate], *, limit: int | None = None, check_price: bool = True,
            one_per_class: bool = False) -> None:
        """Greedy MMR pass: at each step take the best allowed candidate after a same-brand penalty."""
        pool = [c for c in candidates if c.style_id != self.anchor["style_id"] and c.style_id not in self._seen]
        if one_per_class:
            taken = {self.catalog[c.style_id]["class_id"] for c in self.chosen}
            pool = [c for c in pool if self.catalog[c.style_id]["class_id"] not in taken]
        penalty = self.rules["brand_penalty"]
        stop = len(self.chosen) + (self.open_slots if limit is None else limit)
        while pool and self.open_slots > 0 and len(self.chosen) < stop:
            best_i, best_value = None, float("-inf")
            survivors = []
            for c in pool:
                reason = self.block_reason(c, check_price)
                if reason:
                    self._seen.add(c.style_id)
                    self.blocked.append((c, reason))
                    continue
                value = c.score - penalty * self._brands[self.catalog[c.style_id]["brand"]]
                if value > best_value:
                    best_i, best_value = len(survivors), value
                survivors.append(c)
            if best_i is None:
                return
            pick = survivors.pop(best_i)
            item = self.catalog[pick.style_id]
            pick.price_relaxed = item["list_price"] > self.anchor["list_price"] * self.rules["price_ceiling_ratio"]
            self.chosen.append(pick)
            self._seen.add(pick.style_id)
            self._brands[item["brand"]] += 1
            self._same_class += item["class_id"] == self.anchor["class_id"]
            pool = [c for c in survivors if self.catalog[c.style_id]["class_id"] != item["class_id"]] if one_per_class else survivors


def is_near_duplicate(a: dict, b: dict) -> bool:
    """Same class, brand and product line (style name without the model number)."""
    return (a["class_id"] == b["class_id"] and a["brand"] == b["brand"]
            and a["style_name"].rsplit(" ", 1)[0] == b["style_name"].rsplit(" ", 1)[0])
