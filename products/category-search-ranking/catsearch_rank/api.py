"""Endpoints over the published feeds, plus live routing, mounted at /api/category-search/."""
from __future__ import annotations

import json
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query

from .pipeline import load_config, out_dir
from .routing import Router
from .shop import Shop, load_ideas, load_products
from .taxonomy import Taxonomy

router = APIRouter()


def _read(name: str):
    path = out_dir() / name
    if not path.exists():
        raise HTTPException(503, "No published run yet. Run: python tools/run_pipelines.py catsearch_rank")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _taxonomy() -> Taxonomy:
    return Taxonomy.load()


@lru_cache(maxsize=1)
def _router() -> Router:
    return Router.load(_taxonomy(), load_config()["routing"])


@lru_cache(maxsize=1)
def _shop() -> Shop:
    return Shop(_taxonomy(), _router(), load_products(), load_ideas())


@router.get("/tree")
def tree():
    """Every category once, with its parents, and each parent's children in ranked order."""
    tiles = _read("category_tiles.json")["tiles"]
    tax = _taxonomy()
    nodes = [{"id": i, "title": n["title"], "url_path": n["url_path"], "is_leaf": n["class_id"] is not None,
              "parents": [tax.nodes[p]["title"] for p in tax.parents.get(i, [])]} for i, n in tax.nodes.items()]
    return {"roots": tax.roots, "nodes": nodes,
            "children": {p: [{"id": t["category_id"], "rank": t["rank"], "score": t["score"]} for t in ts]
                         for p, ts in tiles.items()}}


@router.get("/tiles/{category_id}")
def tiles(category_id: int):
    tax = _taxonomy()
    if category_id not in tax.nodes:
        raise HTTPException(404, "Unknown category")
    node = tax.nodes[category_id]
    return {"category_id": category_id, "title": node["title"], "url_path": node["url_path"],
            "unique_leaves": len(tax.leaves(category_id)),
            "tiles": _read("category_tiles.json")["tiles"].get(str(category_id), [])}


@router.get("/search")
def search(q: str = Query(..., min_length=1, max_length=80)):
    return _router().route(q)


@router.get("/shop")
def shop(q: str = Query(..., min_length=1, max_length=80)):
    return _shop().search(q)


@router.get("/search/examples")
def examples():
    terms = _read("search_destinations.json")["terms"]
    picked = {}
    for d in terms:  # sorted by volume: the busiest term for each method and label
        picked.setdefault((d["method"], d["label"]), d["term"])
    unsure = [d["term"] for d in terms if d["label"] != "redirect"][:3]
    typed = ["sa370", "fleec epullover", "stridewell runners"]
    return list(dict.fromkeys([t["term"] for t in terms[:4]] + unsure + typed + list(picked.values())))[:12]


@router.get("/metrics")
def metrics():
    """Run metrics, plus planted-term accuracy if `python -m catsearch_rank.planted` has been run."""
    out = _read("metrics.json")
    planted = out_dir() / "planted_eval.json"
    if planted.exists():
        out["planted"] = json.loads(planted.read_text(encoding="utf-8"))
    return out
