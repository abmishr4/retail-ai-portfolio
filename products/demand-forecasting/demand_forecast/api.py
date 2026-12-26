import datetime as dt
import json
from typing import Annotated, Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from . import discount
from .class_split import with_stock
from .pipeline import OUT
from .reorder import reorder

router = APIRouter()
router.get("/reorder")(reorder)


def records(df):
    return json.loads(df.to_json(orient="records", date_format="iso", date_unit="s"))


@router.get("/leaderboard")
def leaderboard():
    return json.loads((OUT / "leaderboard.json").read_text())


@router.get("/importance")
def importance():
    return json.loads((OUT / "feature_importance.json").read_text())


@router.get("/divisions")
def divisions():
    return list(importance())


@router.get("/forecast/{division}")
def forecast(division: str):
    from retail_core import db

    actual = db.query(
        """select order_date as date,sum(sales) actual from fact_order_lines
        join dim_class using(class_id) where order_date between ?-364 and ? and division_name=?
        group by 1 order by 1""",
        [db.as_of_date(), db.as_of_date(), division],
    )
    daily = pd.read_parquet(OUT / "forecast_daily.parquet")
    return dict(actual=records(actual), forecast=records(daily[daily.division == division]))


@router.get("/backtest/{division}")
def backtest(division: str):
    df = pd.read_parquet(OUT / "backtest.parquet")
    return records(df[df.division == division])


@router.get("/class-outlook")
def outlook():
    return records(with_stock(pd.read_parquet(OUT / "class_next4wk.parquet")))


@router.get("/discount/options")
def discount_options():
    return discount.options(OUT)


@router.get("/discount")
def discount_curve(class_name: Annotated[str, Query(max_length=60)], start: dt.date, days: Literal["1", "3", "7"] = "7"):
    allowed = discount.options(OUT)
    if class_name not in allowed["classes"]:
        raise HTTPException(404, "No such category")
    if not allowed["first"] <= start.isoformat() <= allowed["last"]:
        raise HTTPException(422, f"Pick a start from {allowed['first']} to {allowed['last']}")
    return discount.simulate(OUT, class_name, start, int(days))
