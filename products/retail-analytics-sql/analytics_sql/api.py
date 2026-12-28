import json

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

from retail_core import db

from .pipeline import OUT, REPORTS, sql

router = APIRouter()


def records(df):
    return json.loads(df.to_json(orient="records", date_format="iso", date_unit="s"))


def read(report):
    return pd.read_parquet(OUT / f"{report}.parquet")


@router.get("/reports")
def reports():
    return REPORTS


@router.get("/sql/{report}", response_class=PlainTextResponse)
def source(report: str):
    if report not in REPORTS:
        raise HTTPException(404)
    return sql(report)


@router.get("/takeaways")
def takeaways():
    return json.loads((OUT / "takeaways.json").read_text())


@router.get("/scorecard")
def scorecard():
    d = read("scorecard")
    return dict(
        totals=records(d[d.trend_date.isna() & d.department_name.isna()]),
        trend=records(d[d.trend_date.notna()].sort_values("trend_date")),
        departments=records(d[d.department_name.notna()].sort_values("enterprise", ascending=False)),
    )


@router.get("/assortment-gaps")
def gaps(limit: int = Query(100, ge=1, le=1000)):
    d = read("assortment-gaps").sort_values("priority")
    summary = d.groupby("class_name", as_index=False).agg(skus=("sku_id", "size"), missed_sales=("missed_sales", "sum"))
    example = OUT / "assortment-example.json"       # from a separate simulated history, kept out of the totals
    return dict(
        summary=records(summary.sort_values("missed_sales", ascending=False)),
        items=records(d.head(limit)),
        example=json.loads(example.read_text()) if example.exists() else None,
    )


@router.get("/short-picks")
def picks():
    d = read("short-picks")
    cols = ["allocated", "fulfilled", "short_units", "inventory_short"]

    def summarize(keys):
        by = d.groupby([*keys, "vintage"])[cols].sum()
        by["rate"] = by.short_units / by.allocated
        return by.xs("TY", level="vintage").join(by.xs("LY", level="vintage").add_prefix("ly_")).reset_index()

    names = db.query("select store_id, store_name from dim_store")
    stores = summarize(["store_id"]).merge(names, on="store_id").sort_values("rate", ascending=False)
    items = summarize(["store_id", "sku_id"]).sort_values(["short_units", "allocated"], ascending=False)
    return dict(stores=records(stores), items=records(items[items.short_units > 0].groupby("store_id").head(20)))


@router.get("/allocation")
def allocation(weeks: int = Query(14, ge=1, le=14)):
    d = read("allocation")
    d = d[d.week_end.isin(sorted(d.week_end.unique())[-weeks:])]
    return records(
        d.groupby(["week_end", "fulfillment_type"], as_index=False)[["allocated", "fulfilled", "short_units"]].sum()
    )
