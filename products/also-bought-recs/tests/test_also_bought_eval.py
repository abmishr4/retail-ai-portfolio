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
    assert scores["partner_recall"] >= 0.70, scores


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
