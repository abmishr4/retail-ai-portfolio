"""Answers are checked against independent SQL on the raw tables and against the planted truth."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from analyst_agent import analysis as A
from analyst_agent import answer
from analyst_agent.router import parse
from analyst_agent.validator import reconcile, untraced
from app.main import app
from retail_core import db

QUESTIONS = json.loads((Path(__file__).resolve().parents[1] / "eval" / "questions.json").read_text(encoding="utf-8"))
TRUTH = json.loads((db.data_dir() / "ground_truth.json").read_text())
DRIVER_Q = "Why is online Small Appliances down over the last 6 weeks?"


def events(q, last=None):
    return list(answer.run(q, last))


def one(evs, kind):
    return next(e for e in evs if e["type"] == kind)


def test_driver_numbers_match_independent_sql():
    d = TRUTH["yoy_driver"]
    raw = """select sum(l.sales) s, count(distinct l.order_id) o from fact_order_lines l
             join dim_product p using (sku_id)
             where l.channel = 'ONLINE' and p.class_name = 'Small Appliances'
               and l.order_date between cast(? as date) - ? and cast(? as date) - ?"""
    ty, ly = (db.query(raw, [d["window_start"], k, d["window_end"], k]).iloc[0] for k in (0, 364))
    p = parse(DRIVER_Q)
    got = A.totals(p.filters, p.period)["metrics"]
    assert got["sales"]["ty"] == pytest.approx(ty.s) and got["sales"]["ly"] == pytest.approx(ly.s)
    assert got["orders"]["ty"] == ty.o and got["orders"]["ly"] == ly.o


def test_planted_driver_is_explained():
    """Three planted effects: fewer orders, deeper promotion, weaker Email traffic."""
    n = one(events(DRIVER_Q), "narrative")
    titles = [f["title"] for f in n["findings"]]
    assert titles[0] == "Orders did most of the work"
    assert "More sold on promotion" in titles and "Email traffic fell" in titles
    assert "One channel only" in titles  # stores were not touched


def test_unaffected_scope_does_not_get_the_same_story():
    n = one(events("Why did store footwear sales change over the last 6 weeks?"), "narrative")
    assert "Email traffic fell" not in [f["title"] for f in n["findings"]]


def test_planted_cold_snap_is_named():
    n = one(events("Why is Outerwear up in the Midwest over the last 4 weeks?"), "narrative")
    assert any("Cold Snap" in f["text"] for f in n["findings"])


def test_planted_short_pick_stores_rank_on_top():
    stores = db.query("select store_id, store_name from dim_store")
    names = set(stores[stores.store_id.isin(TRUTH["short_picks"]["hot_spot_stores"])].store_name)
    p = parse("Short-pick rate by store, last 26 weeks")
    top = {s["member"] for s in A.fulfillment({}, p.period)["stores"][:5]}
    assert len(top & names) >= 4


def test_every_answer_reconciles():
    for c in QUESTIONS:
        last = parse(c["after"]) if "after" in c else None
        evs = events(c["q"], last)
        assert evs[-1]["type"] == "done"
        if c["kind"] in ("refuse", "help"):
            assert evs[0]["type"] == "message"
            continue
        assert one(evs, "narrative")["headline"]
        assert all(x["ok"] for x in one(evs, "evidence")["checks"]), c["q"]


def test_validator_catches_bad_numbers():
    assert not reconcile("x", [1.0, 2.0], 4.0)["ok"]
    facts = "Sales were $36.7K, down 26.2% from last year."
    assert not untraced("Down 26.2%, to $36.7K.", facts)
    assert untraced("Down 27%, to $36.7K.", facts) == {"27%"}


def test_llm_wording_with_an_invented_number_is_rejected(monkeypatch):
    class R:
        used_llm, value = True, "Sales fell 99.9% because of Email."

    monkeypatch.setattr(answer.llm, "available", lambda: True)
    monkeypatch.setattr(answer.llm, "generate", lambda *a, **k: R())
    n = one(events(DRIVER_Q), "narrative")
    assert n["wording"] == "rules" and "99.9" not in n["headline"]


def test_api_streams_and_remembers_the_session():
    c = TestClient(app)
    r = c.post("/api/analyst/ask", json={"question": DRIVER_Q})
    evs = [json.loads(x) for x in r.text.splitlines()]
    assert [e["type"] for e in evs][:5] == ["trace", "trace", "trace", "trace", "narrative"]
    sid = evs[-1]["session_id"]
    r = c.post("/api/analyst/ask", json={"question": "What about stores?", "session_id": sid})
    got = json.loads(r.text.splitlines()[-1])["intent"]
    assert got["filters"] == {"channel": "STORE", "class": "Small Appliances"} and got["period"]["start"] == "2026-10-18"
    assert c.post("/api/analyst/ask", json={"question": ""}).status_code == 422
    assert c.get("/api/analyst/suggestions").json()["as_of_date"] == "2026-11-28"
    assert c.get("/favicon.ico").status_code == 200
