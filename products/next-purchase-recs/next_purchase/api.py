"""Read endpoints over the published batch tables, mounted at /api/next-purchase/."""
from __future__ import annotations

import json

import pandas as pd
from fastapi import APIRouter, HTTPException

from retail_core import db
from retail_core.formatting import money

from .gate import BLOCK_LABELS
from .pipeline import load_config, out_dir

router = APIRouter()


def _file(name: str) -> str:
    path = out_dir() / name
    if not path.exists():
        raise HTTPException(503, "No published run yet. Run: python tools/run_pipelines.py next_purchase")
    return path.as_posix()


def _json(name: str):
    with open(_file(name), encoding="utf-8") as f:
        return json.load(f)


def _member(customer_id: int) -> dict:
    """Features from the last run plus the loyalty record. 404 if the member is not in scope."""
    df = db.query("select * from read_parquet(?) m join dim_customer d using (customer_id) where customer_id = ?",
                  [_file("customers.parquet"), customer_id])
    if df.empty:
        raise HTTPException(404, "No active member with that ID (no purchase in the last 365 days)")
    r = df.iloc[0]
    mix = [part.rsplit(":", 1) for part in r["division_mix"].split("|")]
    return {
        "customer_id": int(r["customer_id"]), "loyalty_tier": r["loyalty_tier"], "region": r["region"],
        "preferred_divisions": [{"division": d, "share": float(s)} for d, s in mix],
        "recency_days": int(r["recency_days"]), "frequency": int(r["frequency"]),
        "monetary": float(r["monetary"]), "monetary_text": money(float(r["monetary"])),
    }


@router.get("/customers/sample")
def sample():
    out = []
    for pick in _json("sample.json"):
        out.append({**_member(pick["customer_id"]), "label": pick["label"]})
    return out


@router.get("/personas")
def personas():
    """Four members who each show one behaviour clearly. The names are invented."""
    return [{**_member(p["customer_id"]), "name": p["name"], "label": p["label"], "lead": p["lead"]}
            for p in load_config()["personas"]]


@router.get("/opportunity")
def opportunity():
    return _json("opportunity.json")


@router.get("/real")
def real():
    """The same sizing on a real, public dataset. Null when that dataset isn't bundled."""
    return _json("real.json")


@router.get("/customers/{customer_id}")
def customer(customer_id: int):
    profile = _member(customer_id)
    lines = db.query("""
        with names as (select distinct style_id, style_name, class_name, division_name from dim_product)
        select l.order_date, l.channel, n.style_name, n.class_name, n.division_name,
               sum(l.units) units, sum(l.sales) sales
        from fact_order_lines l join names n using (style_id)
        where l.customer_id = ? and l.order_date > ?
        group by all order by l.order_date desc, n.style_name""",
                     [customer_id, (pd.Timestamp(db.as_of_date()) - pd.Timedelta(days=730)).date()])
    timeline = [{"date": r.order_date.strftime("%Y-%m-%d"), "channel": r.channel, "style_name": r.style_name,
                 "class_name": r.class_name, "division_name": r.division_name, "units": int(r.units),
                 "sales": round(float(r.sales), 2), "sales_text": money(float(r.sales))}
                for r in lines.itertuples()]
    return {"profile": profile, "timeline": timeline, "as_of_date": db.as_of_date().isoformat()}


_STYLES = """
    select style_id, any_value(style_name) style_name, any_value(brand) brand, any_value(tier) tier,
           any_value(class_name) class_name, max(list_price) list_price
    from dim_product group by style_id
"""


@router.get("/recs/{customer_id}")
def recommendations(customer_id: int):
    _member(customer_id)
    recs = db.query(f"""select r.*, s.* exclude (style_id) from read_parquet(?) r join ({_STYLES}) s using (style_id)
                        where r.customer_id = ? order by r.rank""", [_file("recs.parquet"), customer_id])
    blocked = db.query(f"""select b.*, s.* exclude (style_id) from read_parquet(?) b join ({_STYLES}) s using (style_id)
                           where b.customer_id = ? and b.blocked_by <> 'not_sellable'
                           order by b.raw_score desc, b.style_id limit 25""", [_file("blocked.parquet"), customer_id])
    unsellable = db.scalar("select count(*) from read_parquet(?) where customer_id = ? and blocked_by = 'not_sellable'",
                           [_file("blocked.parquet"), customer_id])

    def item(r) -> dict:
        return {"style_id": int(r.style_id), "name": r.style_name, "brand": r.brand, "tier": r.tier,
                "class_name": r.class_name, "price_text": money(float(r.list_price)), "intent": r.intent}

    return {
        "recs": [{**item(r), "rank": int(r.rank), "score": float(r.score), "reason": r.reason,
                  "due_date": None if pd.isna(r.due_date) else r.due_date.strftime("%Y-%m-%d")}
                 for r in recs.itertuples()],
        "blocked": [{**item(r), "blocked_by": r.blocked_by, "blocked_label": BLOCK_LABELS[r.blocked_by]}
                    for r in blocked.itertuples()],
        "not_sellable_count": int(unsellable),
    }


@router.get("/metrics")
def metrics():
    """Run metrics, plus the planted-journey scores if `python -m next_purchase.planted` has been run."""
    out = _json("metrics.json")
    planted = out_dir() / "planted_eval.json"
    if planted.exists():
        out["planted"] = json.loads(planted.read_text(encoding="utf-8"))
    return out
