import json

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from demand_forecast import discount
from demand_forecast.api import router
from demand_forecast.pipeline import OUT
from retail_core import db

app = FastAPI()
app.include_router(router)
client = TestClient(app)


def test_lift_matches_ground_truth():
    """The generator says units rise about 1.23x at 15% off and 1.52x at 30% off."""
    assert "1.23 at 15% off, 1.52 at 30% off" in json.loads((db.data_dir() / "ground_truth.json").read_text())["promo_elasticity"]
    lift = json.loads((OUT / "discount.json").read_text())["lift"]
    assert 1 + lift * 0.15 == pytest.approx(1.23, abs=0.04)
    assert 1 + lift * 0.30 == pytest.approx(1.52, abs=0.04)


def test_best_and_break_even():
    """With lift 3 and half the price as cost, margin is 100*(1+3d)*(10(1-d)-5): best at 1/12, back to level at 1/6."""
    line = discount.curve(100, 10, 5, 3, 1)
    assert discount.best_margin(line) == 8
    assert discount.deepest_free(line) == 16
    assert discount.best_margin(discount.curve(100, 10, 5, 1, 1)) == 0


def test_marks_agree_with_the_curve():
    for name in client.get("/discount/options").json()["classes"]:
        r = client.get("/discount", params=dict(class_name=name, start="2026-12-01", days=7)).json()
        margin = [row["margin"] for row in r["curve"]]
        assert margin[r["best"]] == max(margin)
        assert r["best"] <= r["free"]
        assert margin[r["free"]] >= margin[0] - 0.01
        assert r["free"] == 30 or margin[r["free"] + 1] < margin[0]
        assert r["free_range"][0] <= r["free"] <= r["free_range"][1]
        assert len(r["seen"]) == r["events"]


def test_predicts_promotions_it_has_not_seen():
    test = json.loads((OUT / "discount.json").read_text())["test"]
    assert test["events"] > 100
    assert test["error"] < 0.10
    assert test["error"] < test["error_without_lift"] / 2


def test_curve_arithmetic():
    line = discount.curve(units=100, price=10, cost=5, lift=2, paid=1)
    ten = line.loc[10]
    assert (ten.units, ten.sales, ten.margin) == pytest.approx((120, 1080, 480))
    assert discount.deepest_free(line) == 0
    assert discount.deepest_free(discount.curve(100, 10, 1, 2, 1)) == 30
    capped = discount.curve(100, 10, 5, 2, 1, stock=110)
    assert capped.units.max() == 110
    # an in-between case: free up to some depth, then not
    line = discount.curve(100, 10, 5, 3, 1)
    free = discount.deepest_free(line)
    assert line.margin[free] >= line.margin[0] > line.margin[free + 1]


def test_every_category_simulates():
    o = client.get("/discount/options").json()
    assert len(o["classes"]) == db.scalar("select count(*) from dim_class")
    assert o["first"] > str(db.as_of_date())
    weekly = pd.read_parquet(OUT / "class_weekly.parquet")
    for name in o["classes"]:
        r = client.get("/discount", params=dict(class_name=name, start="2026-12-06", days=7)).json()
        full = r["curve"][0]
        want = weekly[(weekly.class_name == name) & (weekly.week_end == "2026-12-12")].forecast.iloc[0]
        if r["stock"] > full["units"]:
            assert full["sales"] == pytest.approx(want, rel=1e-3)
        assert len(r["curve"]) == 31 and 0 <= r["free"] <= 30
        assert np.isfinite([v for row in r["curve"] for v in row.values()]).all()


def test_no_discount_when_stock_runs_out_anyway():
    late = client.get("/discount/options").json()["last"]
    runs = [client.get("/discount", params=dict(class_name=c, start=late, days=7)).json() for c in client.get("/discount/options").json()["classes"]]
    out = [r for r in runs if r["sells_out"]]
    assert out and len(out) < len(runs)
    assert all(r["free"] == 0 for r in out)


def test_bad_requests_are_refused():
    ok = dict(class_name="Jackets", start="2026-12-06", days=7)
    assert client.get("/discount", params=ok).status_code == 200
    assert client.get("/discount", params={**ok, "class_name": "Nope"}).status_code == 404
    for bad in ({"start": "2026-11-29"}, {"start": "2027-06-01"}, {"start": "x"}, {"days": 90}):
        assert client.get("/discount", params={**ok, **bad}).status_code == 422
