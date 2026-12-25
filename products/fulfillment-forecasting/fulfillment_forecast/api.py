import json

import pandas as pd
from fastapi import APIRouter

from .pipeline import OUT
from .staffing import staffing

router = APIRouter()
router.get("/staffing")(staffing)


def records(df):
    return json.loads(df.to_json(orient="records", date_format="iso", date_unit="s"))


@router.get("/leaderboard")
def leaderboard():
    return json.loads((OUT / "leaderboard.json").read_text())


def read(name):
    return pd.read_parquet(OUT / f"{name}.parquet")


@router.get("/levels")
def levels():
    return ["chain", "region", "store"]


@router.get("/series")
def series(level: str):
    d = read("forecast")
    return sorted(d.loc[d.level == level, "series_id"].unique().tolist())


@router.get("/forecast")
def forecast(level: str, series_id: str):
    def select(name):
        d = read(name)
        return records(d[(d.level == level) & (d.series_id == series_id)])

    return dict(actual=select("backtest"), forecast=select("forecast"))


@router.get("/stores")
def stores():
    s = read("stores").set_index("series_id")
    future = read("forecast").groupby("series_id").forecast.sum()
    recent = read("backtest").groupby("series_id").actual.sum()
    s["change"] = future / recent.replace(0, float("nan")) - 1
    return records(s.reset_index().sort_values(["region", "series_id"]))
