"""One full run on the shared dataset: routing accuracy, roll-up totals, QA and the API."""
import json
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from catsearch_rank import pipeline, planted
from catsearch_rank.signals import build
from catsearch_rank.taxonomy import Taxonomy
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


def _load(run_dir, name):
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


def test_routing_accuracy_and_ambiguous_terms(run_dir):
    truth = json.loads((db.data_dir() / "ground_truth.json").read_text(encoding="utf-8"))["search_terms"]
    result = planted.evaluate(_load(run_dir, "search_destinations.json")["terms"], truth, *planted.context())
    assert result["top1_accuracy"] >= 0.85, result
    assert len(result["ambiguous_labels"]) == 3
    assert "redirect" not in result["ambiguous_labels"].values(), result


def test_root_sales_equal_the_sum_of_unique_leaves():
    tax = Taxonomy.load()
    signals = build(tax, db.as_of_date(), 13)
    for node in [*tax.roots, *tax.children[tax.roots[0]]]:
        assert signals.loc[node, "sales"] == pytest.approx(signals.loc[list(tax.leaves(node)), "sales"].sum())


def test_published_feed_passes_qa(run_dir):
    metrics = _load(run_dir, "metrics.json")
    assert all(metrics["qa"].values()), metrics["qa"]
    assert metrics["audit"]["method"] in {"rules", "llm"}
    assert metrics["multi_parent_categories"] > 0


def test_api_and_live_routing(run_dir):
    from catsearch_rank.api import router
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    tree = client.get("/tree").json()
    root = tree["roots"][0]
    assert client.get(f"/tiles/{root}").json()["tiles"][0]["rank"] == 1
    typo = client.get("/search", params={"q": "blendr"}).json()
    assert typo["destination"]["title"] == "Small Appliances" and typo["method"] == "spelling match"
    assert client.get("/search", params={"q": "zzqx"}).json()["label"] == "no_action"
    assert client.get("/search/examples").json()
    assert client.get("/tiles/99999").status_code == 404


def test_everyday_words_reach_a_category():
    from catsearch_rank.api import _router
    go = _router().route
    for q, title in {"shoes": "Footwear", "Men's running shoes": "Mens Sneakers", "womens running shoes": "Womens Sneakers",
                     "wall art": "Wall Decor", "kids shoes": "Kids Footwear"}.items():
        r = go(q)
        assert (r["destination"]["title"], r["label"]) == (title, "redirect"), q
    either = go("running shoes")
    assert either["label"] == "suggest" and len(either["distribution"]) == 2
    assert go("shoe care")["destination"]["title"] == "Shoe Care"  # the catalog's own words win
    assert go("yoga mat")["label"] == "no_action"


def test_every_synonym_points_to_a_real_category():
    from catsearch_rank.api import _router
    from catsearch_rank.pipeline import load_config
    assert len(_router().synonyms) == len(load_config()["routing"]["synonyms"])


def test_shop_answers_each_kind_of_search():
    from catsearch_rank.api import _shop
    search = _shop().search
    typo = search("fleec epullover")
    assert (typo["kind"], typo["title"], typo["meant"]) == ("page", "Fleece", "fleece pullover")
    assert "Fleece Pullover" in typo["groups"][0]["products"][0]["name"]
    model = search("sa370")
    assert model["kind"] == "page" and model["groups"][0]["products"][0]["name"].endswith("SA370")
    assert search("running shoes")["kind"] == "either"
    assert search("yoga mat")["kind"] == "none"
    assert search("gift for dad")["kind"] == "ideas" and len(search("gift for dad")["groups"]) >= 3


def test_saved_ideas_point_to_sellable_categories_and_never_override_a_confident_route():
    from catsearch_rank.api import _shop
    from catsearch_rank.shop import load_ideas
    shop, ideas = _shop(), load_ideas()
    phrases = [s for i in ideas for s in i["searches"]]
    assert len(phrases) == len(set(phrases)) and len(ideas) >= 40
    for idea in ideas:
        assert 2 <= len(idea["picks"]) <= 4, idea["id"]
        for pick in idea["picks"]:
            assert shop.shelf(shop.leaf_of[pick["category"]], set(), 2), pick
    for q in ("coffee beans", "fleec epullover", "grills"):
        assert shop.search(q)["kind"] == "page"


def test_products_shown_are_on_sale_online(run_dir):
    from catsearch_rank.api import _shop
    off = set(db.query("select style_id from dim_online_catalog group by 1 having not bool_or(is_active and is_online)")["style_id"])
    assert off and not off & set(_shop().products["style_id"])
    after = _load(run_dir, "metrics.json")["after_search"]
    assert 0 < after["unnamed_sales"] < after["sales"] and 0 < after["unnamed_searches"] < after["searches"]
