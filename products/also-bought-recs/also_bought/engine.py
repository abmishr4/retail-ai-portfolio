"""Assemble exactly N recommendations per sellable anchor: pairs first, then labelled fallbacks."""
from __future__ import annotations

import pandas as pd

from .catalog import eligible_mask
from .reasons import reason_for
from .rules import Candidate, Selection

REC_COLUMNS = ["anchor_style_id", "rank", "rec_style_id", "score", "strategy", "reason",
               "co_count", "confidence", "lift", "price_relaxed"]


class Recommender:
    def __init__(self, cat: pd.DataFrame, pairs: pd.DataFrame, class_pairs: pd.DataFrame, cfg: dict):
        self.cfg = cfg
        self.cat = cat
        self.items: dict[int, dict] = cat.to_dict("index")
        strong = pairs[pairs["lift"] >= cfg["scoring"]["min_lift"]]
        self.pairs = {a: g for a, g in strong.groupby("anchor_style_id", sort=False)}
        best = cat[eligible_mask(cat)].sort_values(["recent_units", "style_id"], ascending=[False, True])
        self.best_overall = best["style_id"].tolist()
        self.best_by_class = {k: g["style_id"].tolist() for k, g in best.groupby("class_id", sort=False)}
        self.best_by_division = {k: g["style_id"].tolist() for k, g in best.groupby("division_name", sort=False)}
        self.max_units = max(int(best["recent_units"].max() or 1), 1)
        complements = class_pairs[(class_pairs["class_lift"] >= cfg["fallback"]["min_class_lift"])
                                  & (class_pairs["anchor_class_id"] != class_pairs["rec_class_id"])]
        complements = complements.sort_values(["anchor_class_id", "class_lift"], ascending=[True, False])
        self.complements = {k: list(zip(g["rec_class_id"], g["class_lift"], strict=True))
                            for k, g in complements.groupby("anchor_class_id")}

    # -------------------------------------------------------- candidate sources
    def _co_purchase(self, anchor_id: int) -> list[Candidate]:
        g = self.pairs.get(anchor_id)
        if g is None:
            return []
        return [Candidate(int(r.rec_style_id), float(r.score), "co_purchase", int(r.co_count),
                          float(r.confidence), float(r.lift)) for r in g.itertuples()]

    def _class_affinity(self, class_id: int) -> list[Candidate]:
        links = self.complements.get(class_id, [])
        top = links[0][1] if links else 1.0
        out = []
        for rec_class, lift in links:
            styles = self.best_by_class.get(rec_class, [])[: self.cfg["fallback"]["per_class_candidates"]]
            out += [Candidate(s, 0.2 * (lift / top) / (1 + 0.15 * i), "class_affinity") for i, s in enumerate(styles)]
        return sorted(out, key=lambda c: (-c.score, c.style_id))

    def _bestsellers(self, styles: list[int]) -> list[Candidate]:
        return [Candidate(s, 0.1 * self.items[s]["recent_units"] / self.max_units, "fallback_bestseller")
                for s in styles]

    # ---------------------------------------------------------------- assembly
    def recommend(self, anchor_id: int) -> Selection:
        anchor = self.items[anchor_id]
        sel = Selection(anchor, self.items, self.cfg["rules"])
        sel.add(self._co_purchase(anchor_id))
        if sel.open_slots:
            sel.add(self._class_affinity(anchor["class_id"]))
        for styles in (self.best_by_division.get(anchor["division_name"], []), self.best_overall):
            if sel.open_slots:
                sel.add(self._bestsellers(styles))
        if sel.open_slots:
            # Very cheap anchors can have fewer than N items under the ceiling. Fill with the
            # cheapest sellable items and label them, rather than showing a short carousel.
            cheapest = sorted(self.best_overall, key=lambda s: (self.items[s]["list_price"], s))
            for c in self._bestsellers(cheapest):
                if not sel.open_slots:
                    break
                sel.add([c], check_price=False)
        return sel

    def run(self, anchors: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(recommendations, filtered-candidate audit log) for the given anchors."""
        recs, filtered = [], []
        keep = self.cfg["fallback"]["filtered_log_size"]
        for a in anchors:
            sel = self.recommend(a)
            for rank, c in enumerate(sel.chosen, 1):
                recs.append((a, rank, c.style_id, round(c.score, 4), c.strategy,
                             reason_for(c, sel.anchor, self.items[c.style_id], self.cfg["reasons"]),
                             c.co_count, c.confidence, c.lift, c.price_relaxed))
            logged: set[int] = set()
            for c, why in sel.blocked:
                if c.style_id in logged or c.strategy == "fallback_bestseller":
                    continue
                logged.add(c.style_id)
                filtered.append((a, c.style_id, c.strategy, round(c.score, 4), c.co_count, why))
                if len(logged) >= keep:
                    break
        return (pd.DataFrame(recs, columns=REC_COLUMNS),
                pd.DataFrame(filtered, columns=["anchor_style_id", "rec_style_id", "strategy", "score",
                                                "co_count", "blocked_by"]))
