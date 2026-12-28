"""End-to-end run on the shared dataset, scored against the planted patterns."""
import json
import os

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from also_bought import catalog, pipeline, planted
from retail_core import db


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    db.ensure_data()
    previous = os.environ.get("RETAIL_ARTIFACTS_DIR")
    os.environ["RETAIL_ARTIFACTS_DIR"] = str(tmp_path_factory.mktemp("artifacts"))
    pipeline.run()
    yield pipeline.out_dir()
    if previous is None:
        del os.environ["RETAIL_ARTIFACTS_DIR"]
    else:
        os.environ["RETAIL_ARTIFACTS_DIR"] = previous


@pytest.fixture(scope="module")
def recs(run_dir):
    return pd.read_parquet(run_dir / "recs.parquet")


@pytest.fixture(scope="module")
def scores(recs):
    truth = json.loads((db.data_dir() / "ground_truth.json").read_text(encoding="utf-8"))
    return planted.evaluate(recs, catalog.load(), truth, pipeline.load_config()["rules"]["price_ceiling_ratio"])


def test_planted_style_partners_are_recovered(scores):
    assert scores["partner_recall"] == 1.0, scores


def test_complement_classes_are_recommended(scores):
    assert scores["complement_coverage"] >= 0.80, scores


def test_every_sellable_style_has_twelve_sellable_recs(recs):
    cat = catalog.load()
    sellable = set(cat[catalog.eligible_mask(cat)]["style_id"])
    sizes = recs.groupby("anchor_style_id").size()
    assert set(sizes.index) == sellable
    assert (sizes == 12).all()
    assert (recs["anchor_style_id"] != recs["rec_style_id"]).all()
    assert set(recs["rec_style_id"]) <= sellable


def test_api(run_dir, recs):
    from also_bought.api import router
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    anchor = client.get("/styles/search", params={"limit": 3}).json()[0]["style_id"]
    body = client.get(f"/recs/{anchor}").json()
    assert len(body["recs"]) == 12 and body["anchor"]["style_id"] == anchor
    assert client.get(f"/style/{anchor}").json()["has_recommendations"]
    assert client.get("/metrics").json()["coverage"] == 1.0
    assert client.get("/recs/1").status_code == 404


def test_bundle_contract_and_cutoffs(run_dir, recs):
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["holdout"]["hit_rate_at_n"] >= 0.155
    pairs = pd.read_parquet(run_dir / "pairs.parquet")
    assert {"anchor_style_id", "rec_style_id", "co_count", "confidence", "lift"} <= set(pairs)
    assert len(pairs) == m["feed_pairs"] < m["pairs_scored"]
    assert m["channels"] == ["STORE", "ONLINE"] and m["feed_channels"] == ["ONLINE"]
    assert all(t["cutoff"] < m["holdout"]["cutoff"] for t in m["validation"])
    assert m["min_lift"] == max(m["validation"], key=lambda t: (t["hit_rate_at_n"], t["min_lift"]))["min_lift"]
    direct = recs[recs.strategy == "co_purchase"]
    prior = pipeline.load_config()["scoring"]["prior_orders"]
    assert ((direct.co_count + prior) / (direct.co_count / direct.lift + prior)).min() >= m["min_lift"] - 1e-9
    bundle = recs[recs.section == "bundle"]
    classes = catalog.load().class_id
    assert (bundle.anchor_style_id.map(classes) != bundle.rec_style_id.map(classes)).all()
    assert bundle["rank"].max() <= 3
    fallback = bundle[bundle.strategy == "class_affinity"]
    assert len(fallback) and fallback.reason.str.startswith("Often sold with ").all()


def test_shop_examples(run_dir):
    from also_bought.api import router
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    examples = client.get("/examples").json()
    assert len(examples) == len({x["department_name"] for x in examples}) == 5
    for example in examples:
        assert example["has_recommendations"]
        page = client.get(f"/recs/{example['style_id']}").json()
        extras = [r for r in page["recs"] if r["section"] == "bundle"]
        assert len(extras) == 3
        assert page["basket"]["total"] == pytest.approx(page["anchor"]["price"] + sum(r["price"] for r in extras))
    patio, grill = ([r["class_name"] for r in client.get(f"/recs/{i}").json()["recs"] if r["section"] == "bundle"] for i in (examples[0]["style_id"], examples[2]["style_id"]))
    assert set(patio[:2]) == {"Outdoor Lighting", "Patio Decor"}  # every category that qualifies comes before a repeat
    assert set(grill) == {"Grill Accessories", "Grill Fuel"}  # and nothing that merely shares the season
    sock = client.get("/recs/10531").json()
    assert any(r["co_count"] == 1469 and r["blocked_by"] == "offline" for r in sock["filtered"])
    assert all(r["class_name"] != "Socks" for r in sock["recs"] if r["section"] == "bundle")


def test_next_purchase_feed_holds_online_orders_only(run_dir):
    """Counted here from the order lines, without the mining code."""
    feed = pd.read_parquet(run_dir / "pairs.parquet")
    assert list(feed) == ["anchor_style_id", "rec_style_id", "co_count", "support", "confidence", "lift",
                          "class_affinity", "adjusted_lift", "score"]
    assert not feed.duplicated(["anchor_style_id", "rec_style_id"]).any()
    for rec, together in ((10526, 93), (10557, 90)):
        counted = db.scalar(f"""select count(*) from (select order_id from fact_order_lines
            where channel = 'ONLINE' and order_date > DATE '2023-11-28' and order_date <= DATE '2026-11-28'
              and style_id in (10327, {rec}) group by order_id having count(distinct style_id) = 2)""")
        row = feed[(feed.anchor_style_id == 10327) & (feed.rec_style_id == rec)].iloc[0]
        assert row.co_count == counted == together


def test_the_explained_ranking_decision(run_dir, recs):
    example = json.loads((run_dir / "metrics.json").read_text())["example"]
    socks, cleaner = example["picked"], example["popular"]
    assert example["anchor"]["style_id"] == 10327 and example["anchor"]["orders"] == 8300
    assert socks["price"] == cleaner["price"] == 14.99
    assert (cleaner["co_count"], socks["co_count"]) == (211, 196)  # the cleaner leads on count
    assert cleaner["rate"] == pytest.approx(cleaner["overall_rate"], abs=0.001) == pytest.approx(0.025, abs=0.001)
    assert round(socks["lift"], 2) == 2.64
    assert socks["rank"] == 3 and cleaner["rank"] is None
    top = recs[recs.anchor_style_id == 10327].sort_values("rank").head(4)
    assert top.rec_style_id.tolist()[:3] == [10531, 10544, 10526]
    assert top.section.tolist() == ["bundle"] * 3 + ["similar"]


def test_basket_counts_two_matches_once():
    import duckdb

    from also_bought.basket import measure

    con = duckdb.connect()
    con.execute("""create table basket as select * from (values
        (1,1,20),(1,2,5),(1,3,10),(2,1,20),(3,2,5)) t(order_id,style_id,sales)""")
    cat = pd.DataFrame({"list_price": [20, 5, 10]}, index=[1, 2, 3])
    recs = pd.DataFrame({"anchor_style_id": [1, 1, 2], "rec_style_id": [2, 3, 3],
                         "section": ["bundle", "bundle", "similar"]})
    stats = measure(con, recs, cat)
    assert stats["overall"] == dict(cases=2, matches=1, rate=.5, with_avg=35, without_avg=20, difference=15)
    assert stats["1"]["total"] == 35


def test_gap_weights_by_matches_and_skips_unmatched_products():
    from also_bought.basket import comparison

    stats = pd.DataFrame({
        "matches": [2, 1, 0, 3],
        "with_avg": [110, 15, None, 200],
        "without_avg": [100, 20, 900, None],
    })
    assert comparison(stats)["difference"] == pytest.approx((2 * 10 - 5) / 3)
    assert comparison(stats.iloc[2:])["difference"] is None
