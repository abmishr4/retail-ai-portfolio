"""One full batch run on the shared dataset, scored against the planted customer journeys."""
import json
import os

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from next_purchase import engine, opportunity, pipeline, planted
from retail_core import db


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    db.ensure_data()
    previous = os.environ.get("RETAIL_ARTIFACTS_DIR")
    os.environ["RETAIL_ARTIFACTS_DIR"] = str(tmp_path_factory.mktemp("artifacts"))
    pipeline.run()  # no also-bought table here, so this also covers the built-in pair graph
    yield pipeline.out_dir()
    if previous is None:
        del os.environ["RETAIL_ARTIFACTS_DIR"]
    else:
        os.environ["RETAIL_ARTIFACTS_DIR"] = previous


@pytest.fixture(scope="module")
def recs(run_dir):
    return pd.read_parquet(run_dir / "recs.parquet")


@pytest.fixture(scope="module")
def truth():
    return json.loads((db.data_dir() / "ground_truth.json").read_text(encoding="utf-8"))


def _online() -> set:
    return set(db.query("select style_id from dim_online_catalog where is_online")["style_id"])


def test_replenishers_see_their_item_again(recs, truth):
    result = planted.replenishment_recall(recs, truth["replenishment"], _online())
    assert result["replenishment_recall"] >= 0.80, result


def test_upgrades_are_anticipated(truth):
    # Four snapshots keep this fast; `python -m next_purchase.planted` covers every journey.
    cutoffs = planted.every_n_days(300)
    result = planted.upgrade_recall(pipeline.load_config(), truth["upgrades"], cutoffs)
    assert result["upgrade_cases"] > 200
    assert result["upgrade_recall"] >= 0.60, result


def test_backtest_beats_popularity(run_dir):
    backtest = json.loads((run_dir / "metrics.json").read_text())["backtest"]
    assert backtest["hit_rate_at_n"] > backtest["popularity_baseline"], backtest


def test_slates_are_clean(recs):
    assert not recs.duplicated(["customer_id", "style_id"]).any()
    assert recs["rank"].between(1, 20).all()
    assert set(recs["style_id"]) <= _online()


def test_gate_withholds_kids_items_without_kids_history(recs):
    kids_buyers = db.query("select distinct customer_id from fact_order_lines l join dim_product p using (sku_id) "
                           "where p.department_name like 'Kids%' and customer_id is not null")["customer_id"]
    kids_styles = db.query("select distinct style_id from dim_product where department_name like 'Kids%'")["style_id"]
    shown = recs[recs["style_id"].isin(kids_styles)]
    assert shown["customer_id"].isin(kids_buyers).all()


def test_no_data_after_the_cutoff_is_used():
    cutoff = db.as_of_date().replace(month=6, day=1)
    cfg = pipeline.load_config()
    some = db.query("select customer_id from dim_customer order by customer_id limit 300")["customer_id"].tolist()
    run = engine.score(cutoff, cfg, pd.DataFrame(columns=["anchor_style_id", "rec_style_id", "co_count",
                                                          "confidence", "lift"], dtype="float64"), customers=some)
    assert run.customers["last_order_date"].max() <= pd.Timestamp(cutoff)


def test_api(run_dir, recs):
    from next_purchase.api import router
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    sample = client.get("/customers/sample").json()
    assert len(sample) == 20
    cid = sample[0]["customer_id"]
    assert client.get(f"/customers/{cid}").json()["timeline"]
    assert client.get(f"/recs/{cid}").json()["recs"]
    assert client.get("/metrics").json()["members"] > 0
    assert client.get("/customers/1").status_code == 404


def test_opportunity_adds_up(run_dir):
    o = json.loads((run_dir / "opportunity.json").read_text())
    assert sum(o["outcomes"].values()) == pytest.approx(o["due_value"], abs=1)
    assert sum(c["value"] for c in o["by_class"]) == pytest.approx(o["outcomes"]["lost"], abs=1)
    assert all(v > 0 for v in o["outcomes"].values())
    assert o["lost_year_before"] == pytest.approx(o["outcomes"]["lost"], rel=0.25)


def test_opportunity_never_counts_one_purchase_twice():
    as_of, cfg = db.as_of_date(), pipeline.load_config()["opportunity"]
    events = opportunity._year(as_of, cfg, cfg["grace_cycles"])
    purchases = db.scalar("select count(*) from (select distinct customer_id, style_id, order_date "
                          "from fact_order_lines where customer_id is not null)")
    assert 0 < len(events) < purchases
    assert set(events["outcome"]) <= set(opportunity.OUTCOMES)


def test_personas_lead_with_the_behaviour_they_show(recs):
    top = recs[recs["rank"] == 1].set_index("customer_id")["intent"]
    for p in pipeline.load_config()["personas"]:
        assert top[p["customer_id"]] == p["lead"], p


def test_nobody_is_offered_a_second_grill_or_an_upgrade_straight_after_buying(recs):
    cfg, as_of = pipeline.load_config(), pd.Timestamp(db.as_of_date())
    once = cfg["gate"]["one_is_enough"]
    bought = db.query("""select customer_id, class_name, max(order_date) as last from fact_order_lines join dim_class using (class_id)
                         where customer_id is not null group by all""")
    assert set(once["classes"]) <= set(bought["class_name"])
    names = db.query("select distinct style_id, class_name from dim_product")
    shown = recs.merge(names, on="style_id").merge(bought, on=["customer_id", "class_name"])
    age = (as_of - pd.to_datetime(shown["last"])).dt.days
    assert not (shown["class_name"].isin(once["classes"]) & (age < once["days"])).any()
    assert (age[shown["intent"] == "upgrade"] >= cfg["upgrade"]["min_days"]).all()


def test_an_item_never_goes_with_its_own_kind(recs):
    names = db.query("select style_name, any_value(class_name) as class_name, any_value(style_id) as style_id from dim_product group by 1")
    c = recs[recs["intent"] == "complement"].head(20000)
    anchor = c["reason"].str.extract(r"^Goes with the (.+) you bought ")[0].map(names.set_index("style_name")["class_name"])
    own = c["style_id"].map(db.query("select distinct style_id, class_name from dim_product").set_index("style_id")["class_name"])
    assert anchor.notna().all() and (anchor != own).all()
