"""Read-only endpoints over the published batch tables, mounted at /api/also-bought/."""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from retail_core.formatting import count, money

from . import basket as basket_metrics
from . import catalog
from .pipeline import load_config, out_dir
from .rules import BLOCK_LABELS

router = APIRouter()


@lru_cache(maxsize=1)
def _load(folder: str, version: float):
    """Cached per published run: a new pipeline run changes the mtime and invalidates it."""
    base = out_dir()
    recs = pd.read_parquet(base / "recs.parquet")
    filtered = pd.read_parquet(base / "filtered.parquet")
    metrics = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
    basket = pd.read_parquet(base / "basket.parquet").set_index("anchor")
    # Older exports have per-product averages but a pooled headline.
    if "basket_method" not in metrics:
        metrics["basket"].update(basket_metrics.comparison(basket))
    stats = json.loads(basket.to_json(orient="index"))
    return (catalog.load(), {k: g for k, g in recs.groupby("anchor_style_id")},
            {k: g for k, g in filtered.groupby("anchor_style_id")}, metrics, stats)


def _data():
    path = out_dir() / "metrics.json"
    if not path.exists():
        raise HTTPException(503, "No published run yet. Run: python tools/run_pipelines.py also_bought")
    return _load(str(path), path.stat().st_mtime)


def _style(item: pd.Series) -> dict:
    return {
        "style_id": int(item["style_id"]), "name": item["style_name"], "brand": item["brand"], "tier": item["tier"],
        "model_number": item["model_number"], "class_name": item["class_name"],
        "department_name": item["department_name"],
        "division_name": item["division_name"], "price": float(item["list_price"]),
        "price_text": money(float(item["list_price"])), "online": bool(item["is_online"]),
        "active": bool(item["is_active"]), "dc_units": int(item["dc_units"]),
        "dc_units_text": count(int(item["dc_units"])),
    }


@router.get("/styles/search")
def search(q: str = Query("", max_length=80), limit: int = Query(12, ge=1, le=50)):
    """Name, brand or model number; every word must match. Empty query lists bestsellers."""
    cat, recs, _, _, _ = _data()
    hits = cat[cat["style_id"].isin(recs)]
    text = (hits["brand"] + " " + hits["style_name"] + " " + hits["model_number"] + " " + hits["class_name"]).str.lower()
    for word in q.lower().split():
        hits = hits[text.loc[hits.index].str.contains(word, regex=False)]
    hits = hits.sort_values(["recent_units", "style_id"], ascending=[False, True]).head(limit)
    return [_style(r) for _, r in hits.iterrows()]


@router.get("/style/{style_id}")
def style(style_id: int):
    cat, recs, _, _, _ = _data()
    if style_id not in cat.index:
        raise HTTPException(404, "Unknown style")
    return {**_style(cat.loc[style_id]), "has_recommendations": style_id in recs}


@router.get("/recs/{style_id}")
def recommendations(style_id: int):
    cat, recs, filtered, metrics, stats = _data()
    if style_id not in recs:
        raise HTTPException(404, "No recommendations: unknown style, or it is not sellable online today")
    rows = [{**_style(cat.loc[r.rec_style_id]), "rank": int(r.rank), "score": float(r.score),
             "section": r.section, "strategy": r.strategy, "reason": r.reason, "co_count": int(r.co_count),
             "confidence": None if pd.isna(r.confidence) else float(r.confidence),
             "lift": None if pd.isna(r.lift) else float(r.lift)}
            for r in recs[style_id].itertuples()]
    blocked = []
    if style_id in filtered:
        for r in filtered[style_id].itertuples():
            blocked.append({**_style(cat.loc[r.rec_style_id]), "co_count": int(r.co_count),
                            "score": r.score, "strategy": r.strategy, "blocked_by": r.blocked_by, "blocked_label": BLOCK_LABELS[r.blocked_by]})
    ceiling = float(cat.loc[style_id, "list_price"]) * load_config()["rules"]["price_ceiling_ratio"]
    return {"anchor": _style(cat.loc[style_id]), "recs": rows, "filtered": blocked,
            "basket": stats.get(str(style_id)),
            "price_ceiling_text": money(ceiling), "run_id": metrics["run_id"]}


@router.get("/metrics")
def metrics():
    """Run metrics, plus the planted-pattern scores if `python -m also_bought.planted` has been run."""
    out = dict(_data()[3])
    planted = out_dir() / "planted_eval.json"
    if planted.exists():
        result = json.loads(planted.read_text(encoding="utf-8"))
        if result.get("run_id") == out["run_id"]:
            out["planted"] = result
    return out


@router.get("/examples")
def examples():
    cat, recs, _, _, _ = _data()
    eligible = cat[catalog.eligible_mask(cat)]
    ranked = eligible.sort_values(["recent_units", "style_id"], ascending=[False, True])
    selected = []
    departments = set()
    for key in (10914, 10593, 10836, 10644, *ranked.index):
        if key not in recs or key not in eligible.index:
            continue
        item = eligible.loc[key]
        if item.department_name in departments or item.class_name == "Socks":
            continue
        bundle = recs[key].loc[recs[key].section == "bundle"]
        if len(bundle) != 3 or not bundle.rec_style_id.isin(eligible.index).all():
            continue
        selected.append({**_style(item), "has_recommendations": True})
        departments.add(item.department_name)
        if len(selected) == 5:
            break
    return selected
