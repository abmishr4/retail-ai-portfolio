"""The report's worked examples must match the simulation's own rows, and stay apart from the retailer's figures."""
import ast
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from analytics_sql.api import gaps
from analytics_sql.assortment import examples
from analytics_sql.assortment.controlled.config import ControlledConfig
from analytics_sql.assortment.controlled.observable import simulate
from retail_core import db


@pytest.fixture(scope="module")
def obs():
    return simulate(ControlledConfig(), class_ids=[examples.CLASS_ID])


@pytest.fixture(scope="module")
def shown():
    return gaps(limit=1)["example"]


def total(table, column="sales", sku=None, first=None, last=None):
    """A plain sum over the source rows."""
    t = table[(table["business_date"] >= pd.Timestamp(first)) & (table["business_date"] <= pd.Timestamp(last))]
    return sum(t[t["sku_id"] == sku][column] if sku else t[column])


def test_the_published_examples_are_what_the_simulation_gives(obs, shown):
    again = examples.summarize(obs, db.query("select sku_id, style_name, class_name from dim_product"), db.query("select store_id, region from dim_store"))
    assert again == shown and shown["source"] == "controlled simulation" and shown["as_of"] == db.as_of_date().isoformat()


def test_the_two_products_have_the_same_stores_and_different_peaks(obs, shown):
    healthy, shrunk = shown["comparison"]
    region = db.query("select store_id, region from dim_store").set_index("store_id")["region"]
    for x in (healthy, shrunk):
        d = obs.inventory_daily[obs.inventory_daily["sku_id"] == x["sku_id"]].set_index("business_date")
        assert d["stores_stocked"].iloc[-1] == x["stores_now"] and d["stores_stocked"].max() == x["stores_peak"]
        assert d.at[pd.Timestamp(x["peak_date"]), "stores_stocked"] == x["stores_peak"]
        assert (d.loc[d.index > pd.Timestamp(x["peak_date"]), "stores_stocked"] < x["stores_peak"]).all()
        assert x["retention"] == x["stores_now"] / x["stores_peak"] and d["clearance_units"].iloc[-1] == 0
    p = db.query("select sku_id, class_id, season_profile from dim_product").set_index("sku_id").loc[[healthy["sku_id"], shrunk["sku_id"]]]
    assert p["class_id"].nunique() == 1 and set(p["season_profile"]) == {"flat"}          # a season can't explain it
    assert healthy["stores_now"] == shrunk["stores_now"] and healthy["retention"] >= .9 and shrunk["retention"] <= .4
    a = obs.store_assortment[(obs.store_assortment["sku_id"] == healthy["sku_id"]) & obs.store_assortment["effective_to"].isna()]
    assert set(a["store_id"].map(region)) == {healthy["region"]}


def test_the_estimate_adds_up_from_the_source_rows(obs, shown):
    e = shown["estimate"]
    assert date.fromisoformat(e["class_to"]) - date.fromisoformat(e["class_from"]) == timedelta(days=6) and e["class_to"] == e["date"]
    online, store = (total(t, first=e["class_from"], last=e["class_to"]) for t in (obs.online_transactions, obs.store_transactions))
    mine = total(obs.store_transactions, sku=e["sku_id"], first=e["date"], last=e["date"])
    assert e["class_online_sales"] == pytest.approx(online) and e["class_store_sales"] == pytest.approx(store) and e["store_sales"] == pytest.approx(mine) and mine > 0
    assert e["missed_sales"] == pytest.approx(mine * online / (online + store))
    c = obs.catalog_availability[obs.catalog_availability["sku_id"] == e["sku_id"]]
    then = c[(c["effective_from"] <= e["date"]) & (c["effective_to"].isna() | (c["effective_to"] > e["date"]))]
    assert len(then) == 1 and then["is_active"].all() and not then["is_online"].any()         # it was missing that day


def test_sales_after_publication_cover_thirty_complete_days(obs, shown):
    r = shown["restored"]
    live, first, last = (date.fromisoformat(r[k]) for k in ("published", "from", "to"))
    assert first == live + timedelta(days=1) and last == live + timedelta(days=30) and last <= db.as_of_date()
    assert r["online_sales"] == pytest.approx(total(obs.online_transactions, sku=r["sku_id"], first=first, last=last))
    assert r["online_units"] == total(obs.online_transactions, "units", r["sku_id"], first, last)
    e = obs.publication_events[obs.publication_events["sku_id"] == r["sku_id"]].set_index("event_date")
    assert e.at[pd.Timestamp(live), "event_type"] == "restoration" and not ((e.index > pd.Timestamp(live)) & (e.index <= pd.Timestamp(last))).any()
    assert r["sku_id"] == shown["estimate"]["sku_id"]


def test_the_examples_stay_out_of_the_report_totals():
    d = gaps(limit=1000)
    assert sum(r["missed_sales"] for r in d["summary"]) == pytest.approx(db.query(f"select sum(missed_sales) s from '{(db.artifacts_dir() / 'analytics/assortment-gaps.parquet').as_posix()}'").s[0])
    assert len(d["items"]) == 209 and len({r["style_id"] for r in d["items"]}) == 45
    names = {n.module or "" for n in ast.walk(ast.parse(Path(examples.__file__).read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom)}
    assert not [n for n in names if n.endswith(("evaluation", "diagnostics", "plan"))]           # the hidden truth is never read
