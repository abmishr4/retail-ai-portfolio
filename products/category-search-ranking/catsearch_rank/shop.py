"""What a shopper sees after searching: products on the routed page, or saved answers for a vague need.

Vague searches ("gift for dad") have no page of their own. A language model chose categories for the
common ones once, offline (ideas.json), so a search costs nothing and never waits for a model.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pandas as pd

from retail_core import db

from .routing import Router, normalise, similarity
from .taxonomy import Taxonomy

IDEAS_PATH = Path(__file__).with_name("ideas.json")
SAME_IDEA = 0.88     # how alike a search must be to a saved one to share its answer
LOOKBACK_DAYS = 91


def load_ideas() -> list[dict]:
    return json.loads(IDEAS_PATH.read_text(encoding="utf-8"))["ideas"]


def load_products() -> pd.DataFrame:
    """One row per style that is on sale online today, best sellers first."""
    return db.query("""
        select style_id, any_value(style_name) as name, any_value(class_id) as class_id, any_value(class_name) as class_name,
               min(list_price) as price, coalesce(any_value(s.units), 0) as units
        from dim_product p join dim_online_catalog c using (sku_id, style_id)
        left join (select style_id, sum(units) units from fact_order_lines
                   where channel = 'ONLINE' and order_date > ? group by style_id) s using (style_id)
        where c.is_active and c.is_online group by style_id order by units desc, style_id""",
                    [db.as_of_date() - timedelta(days=LOOKBACK_DAYS)])


def sales_after_search(tax: Taxonomy) -> dict:
    """How much online demand depends on routing: searches that are not simply a category's name."""
    rows = db.query("""
        select search_term, any_value(searches) as searches, sum(f.orders * t.aov) as sales
        from dim_search_term join fact_search_clicks f using (term_id)
        join (select category_id, sum(sales) / nullif(sum(orders), 0) as aov from fact_category_traffic group by 1) t
          using (category_id) group by search_term""")
    titles = {normalise(n["title"]) for n in tax.nodes.values()}
    other = ~rows["search_term"].map(normalise).isin(titles)
    return {"searches": int(rows["searches"].sum()), "sales": round(float(rows["sales"].sum()), 2),
            "unnamed_searches": int(rows.loc[other, "searches"].sum()),
            "unnamed_sales": round(float(rows.loc[other, "sales"].sum()), 2)}


class Shop:
    def __init__(self, tax: Taxonomy, router: Router, products: pd.DataFrame, ideas: list[dict]):
        self.tax, self.router, self.ideas = tax, router, ideas
        self.products = products.assign(words=[set(normalise(n).split()) for n in products["name"]])
        self.saved = {normalise(s): idea for idea in ideas for s in idea["searches"]}
        self.leaf_of = {n["title"]: i for i, n in tax.nodes.items() if n["class_id"] is not None}

    def idea(self, key: str) -> dict | None:
        if key in self.saved:
            return self.saved[key]
        best = max(self.saved, key=lambda s: similarity(key, s), default=None)
        return self.saved[best] if best and similarity(key, best) >= SAME_IDEA else None

    def meant(self, key: str) -> str | None:
        """The product word behind a misspelling, for 'Showing results for ...'."""
        r = self.router
        known = key in r.vocabulary or key in r.synonyms or any(w in r.models for w in key.split())
        if known or any(f" {b} " in f" {key} " for b in r.brands):
            return None
        best = max(r.vocabulary, key=lambda v: similarity(key, v))
        return best if similarity(key, best) >= r.cfg["fuzzy_cutoff"] else None

    def shelf(self, category_id: int, words: set[str], n: int) -> list[dict]:
        """Products in a category: closest to the words typed, then best selling."""
        classes = {self.tax.nodes[leaf]["class_id"] for leaf in self.tax.leaves(category_id)}
        p = self.products[self.products["class_id"].isin(classes)]
        p = p.assign(hits=[len(words & w) for w in p["words"]]).sort_values("hits", ascending=False, kind="stable")
        return p.head(n)[["style_id", "name", "class_name", "price"]].to_dict("records")

    def search(self, q: str) -> dict:
        key, route = normalise(q), self.router.route(q)
        idea = None if route["label"] == "redirect" else self.idea(key)
        out = {"route": route, "clicks": self.router.volume.get(key, 0), "meant": None}
        if idea:
            groups = [{"title": p["category"], "why": p["why"], "products": self.shelf(self.leaf_of[p["category"]], set(), 2)}
                      for p in idea["picks"]]
            return {**out, "kind": "ideas", "title": idea["title"], "groups": groups}
        if route["label"] == "no_action":
            return {**out, "kind": "none", "title": None, "groups": []}
        out["meant"] = self.meant(key)
        words = set((out["meant"] or key).split())
        if route["label"] == "redirect":
            d = route["destination"]
            return {**out, "kind": "page", "title": d["title"],
                    "groups": [{"title": d["title"], "why": None, "products": self.shelf(d["category_id"], words, 8)}]}
        likely = [d for d in route["distribution"] if d["share"] >= 0.15][:3]
        return {**out, "kind": "either", "title": None, "groups": [
            {"title": d["title"], "why": None, "products": self.shelf(d["category_id"], words, 4)} for d in likely]}
