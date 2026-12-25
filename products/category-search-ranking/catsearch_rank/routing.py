"""Route a search term to a landing category with a graded confidence.

Behaviour comes first: what people clicked and bought after searching the term.
Text matching (model number, category, product noun, brand, fuzzy spelling) covers
terms with little or no history. The batch job and the live API use this one class.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import pandas as pd

from retail_core import db

from .taxonomy import Taxonomy

FILLER = {"cheap", "best", "buy", "shop", "for", "the", "a"}
PEOPLE = {"men", "women", "kid"}    # after normalise()


def singular(word: str) -> str:
    if len(word) > 4 and word.endswith(("sses", "ches", "shes", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def normalise(text: str) -> str:
    words = re.sub(r"[^a-z0-9&]+", " ", re.sub(r"['’]", "", text.lower())).split()
    kept = [singular(w) for w in words if w not in FILLER]
    return " ".join(kept or words)


def similarity(a: str, b: str) -> float:
    """Character similarity ignoring spaces, so 'fleec epullover' still matches."""
    return SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()


class Router:
    def __init__(self, tax: Taxonomy, clicks: pd.DataFrame, products: pd.DataFrame, cfg: dict):
        """clicks: search_term, category_id, clicks, orders.
        products: one row per style with class_id, brand, model_number, noun, weight."""
        self.cfg, self.tax = cfg, tax
        leaf_of = {n["class_id"]: i for i, n in tax.nodes.items() if n["class_id"] is not None and n["is_active"]}

        self.behaviour: dict[str, dict[int, float]] = {}
        self.volume: dict[str, int] = {}
        for r in clicks.itertuples():
            key = normalise(r.search_term)
            bucket = self.behaviour.setdefault(key, {})
            bucket[r.category_id] = bucket.get(r.category_id, 0.0) + r.clicks + cfg["order_weight"] * r.orders
            self.volume[key] = self.volume.get(key, 0) + int(r.clicks)

        p = products.assign(leaf=products["class_id"].map(leaf_of)).dropna(subset=["leaf"])
        p = p.assign(leaf=p["leaf"].astype(int))

        def weights(column: str) -> dict[str, dict[int, float]]:
            g = p.groupby([column, "leaf"])["weight"].sum()
            out: dict[str, dict[int, float]] = {}
            for (key, leaf), w in g.items():
                out.setdefault(normalise(key), {})[int(leaf)] = float(w) + 1.0
            return out

        self.models = weights("model_number")
        self.brands = weights("brand")
        # Vocabulary: what a shopper might type -> (categories it means, how it was found).
        self.vocabulary: dict[str, tuple[dict[int, float], str]] = {}
        for key, dist in weights("noun").items():
            self.vocabulary[key] = (dist, "product noun")
        for i, n in tax.nodes.items():
            if n["is_active"] and tax.parents.get(i):
                self.vocabulary[normalise(n["title"])] = ({i: 1.0}, "category title")
        # Synonyms never replace what the catalog itself calls something.
        by_title = {n["title"]: i for i, n in tax.nodes.items() if n["is_active"]}
        self.synonyms = {normalise(word): {by_title[t]: 1.0 for t in titles}
                         for word, titles in cfg.get("synonyms", {}).items()}

    @classmethod
    def load(cls, tax: Taxonomy, cfg: dict) -> Router:
        clicks = db.query("select search_term, category_id, clicks, orders from dim_search_term "
                          "join fact_search_clicks using (term_id)")
        products = db.query("""
            with style as (
                select style_id, any_value(class_id) class_id, any_value(brand) brand,
                       any_value(model_number) model_number, any_value(style_name) style_name
                from dim_product group by style_id
            ), demand as (select style_id, sum(units) weight from fact_order_lines
                          where channel = 'ONLINE' and order_date > ? group by style_id)
            select style.*, coalesce(weight, 0) weight from style left join demand using (style_id)""",
                            [(pd.Timestamp(db.as_of_date()) - pd.Timedelta(days=91)).date()])
        # "Brand Adjective Noun Model" -> Noun
        products["noun"] = [" ".join(name[len(brand):].split()[1:-1])
                            for name, brand in zip(products["style_name"], products["brand"], strict=True)]
        return cls(tax, clicks, products, cfg)

    # ----------------------------------------------------------------- matching
    def _closest(self, key: str) -> tuple[str | None, float]:
        """Most similar vocabulary entry or previously searched term."""
        best, score = None, 0.0
        for candidate in [*self.vocabulary, *self.behaviour]:
            s = similarity(key, candidate)
            if s > score:
                best, score = candidate, s
        return (best, score) if score >= self.cfg["fuzzy_cutoff"] else (None, score)

    def _for_person(self, words: list[str]) -> dict[int, float]:
        """'mens running shoes': the synonym's categories, kept to the ones for that person."""
        person = words[0] if words and words[0] in PEOPLE else None
        found = self.synonyms.get(" ".join(words[1:]), {}) if person else {}
        return {c: w for c, w in found.items() if normalise(self.tax.nodes[c]["title"]).split()[0] == person}

    def _lexical(self, key: str) -> tuple[dict[int, float], float, str]:
        """(distribution, match quality in [0, 1], method)."""
        words = key.split()
        for w in words:
            if w in self.models:
                return self.models[w], 1.0, "model number"
        if key in self.vocabulary:
            dist, method = self.vocabulary[key]
            return dist, 1.0, method
        if key in self.synonyms:
            return self.synonyms[key], 1.0, "synonym"
        narrowed = self._for_person(words)
        if narrowed:
            return narrowed, 1.0, "synonym"
        for brand, classes in self.brands.items():
            if f" {brand} " in f" {key} ":
                rest = " ".join(f" {key} ".replace(f" {brand} ", " ").split())
                if not rest:
                    return classes, 1.0, "brand"
                dist, quality, _ = self._lexical(rest)
                within = {c: w for c, w in dist.items() if c in classes}
                if within:
                    return within, quality, "brand + product"
                return (dist, quality, "brand + product") if dist else (classes, 0.6, "brand")
        match, score = self._closest(key)
        if match is None:
            # Last resort: a phrase inside the query ("winter jacket" -> "jacket"),
            # trusted in proportion to how much of the query it explains.
            for size in range(len(words) - 1, 0, -1):
                for i in range(len(words) - size + 1):
                    phrase = " ".join(words[i:i + size])
                    if phrase in self.vocabulary:
                        return self.vocabulary[phrase][0], size / len(words), "partial match"
            return {}, 0.0, "none"
        dist = self.vocabulary[match][0] if match in self.vocabulary else self.behaviour[match]
        return dist, score, "spelling match"

    # ------------------------------------------------------------------ routing
    def route(self, term: str) -> dict:
        key = normalise(term)
        cfg = self.cfg
        dist, confidence, method = {}, 0.0, "none"
        seen = self.behaviour.get(key)
        if seen:
            total, n = sum(seen.values()), self.volume[key]
            dist, method = {c: w / total for c, w in seen.items()}, "click behaviour"
            confidence = max(dist.values()) * n / (n + cfg["volume_prior"])
        if key and (not seen or self.volume[key] < cfg["min_clicks"]):
            found, quality, how = self._lexical(key)
            if found:
                total = sum(found.values())
                lexical = {c: w / total for c, w in found.items()}
                text_confidence = max(lexical.values()) * quality * (1.0 if how == "model number" else cfg["fuzzy_trust"])
                if text_confidence > confidence:
                    dist, confidence, method = lexical, text_confidence, how
        ordered = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        label = ("redirect" if confidence >= cfg["redirect_at"]
                 else "suggest" if confidence >= cfg["suggest_at"] else "no_action")

        def describe(cid: int, share: float) -> dict:
            node = self.tax.nodes[cid]
            return {"category_id": int(cid), "title": node["title"], "url_path": node["url_path"],
                    "share": round(float(share), 4)}

        return {"term": term, "destination": describe(*ordered[0]) if ordered else None,
                "confidence": round(float(confidence), 4), "label": label, "method": method,
                "distribution": [describe(c, s) for c, s in ordered]}
