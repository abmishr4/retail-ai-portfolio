"""Answers are checked against independent SQL on the raw tables and against the planted truth."""
import json
import re
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from analyst_agent import agent, answer, dates, saved_answers
from analyst_agent import analysis as A
from analyst_agent.router import parse
from analyst_agent.semantic import METRICS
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


def test_number_tracing_allows_rounding_dates_and_spans_only():
    facts = "Sales were $36,712, down 26.2%. Orders were 1,204 from 2026-10-18 to 2026-11-28."
    assert not untraced("Over 6 weeks to Nov 28, 2026 sales were $36.7K or $37K, down 26%, on 1,204 orders in FY2026.", facts)
    assert untraced("Sales were $36.9K", facts) == {"$36.9K"}
    assert untraced("Down 1,204%", facts) == {"1204%"}      # right digits, wrong unit
    assert untraced("Down 26.24%", facts) == {"26.24%"}     # more precise than the evidence
    assert untraced("18 stores", facts) == {"18"}           # the day of a date is not a figure
    for text in ("a decline 30%", "margin 45%", "it may 5% fall", "$12 may be lost", "the last week 31% lower", "top 7%", "in 2025 million",
                 "Nov 28.4%", "5 million orders", "1,500 days"):
        assert untraced(text, facts), text                  # date wording cannot hide a figure


def test_trend_answer_describes_the_weeks_before_the_year():
    q = "How is email traffic trending over the last 6 weeks?"
    n = one(events(q), "narrative")
    raw = db.query("""select sum(visits) v from fact_web_traffic where marketing_channel = 'Email'
                      and date between date '2026-10-18' and date '2026-11-28'
                      group by date_diff('day', date '2026-10-18', date) // 7 order by any_value(date)""").v.tolist()
    assert len(raw) == 6
    text = n["headline"]
    first, last = (METRICS["visits"].format(raw[k]) for k in (0, -1))
    assert f"from {first} a week to {last} a week" in text or f"{first} a week in the first full week" in text
    assert text.index("a week") < text.index("last year")
    assert text.endswith("and the gap is narrowing.")  # -40.2% in the first week, -31.3% in the last


@pytest.mark.parametrize(("values", "direction", "pace"), [
    ([100, 90, 70, 40], "down", "speeding up"), ([100, 70, 60, 58], "down", "easing"), ([100, 90, 80, 70], "down", "steady"),
    ([100, 60, 50, 70], "down", "reversing"), ([100, 80, 60, 65, 40], "down", None), ([100, 101, 99, 100], "flat", None), ([100, 105, 115, 140], "up", "speeding up")])
def test_trend_shape(monkeypatch, values, direction, pace):
    p = dates.resolve(f"last {len(values)} weeks").period
    weeks = [str(p.start + timedelta(days=7 * k)) for k in range(len(values))]
    monkeypatch.setattr(A, "daily", lambda *a, **k: {"dates": weeks, "ty": values, "ly": [], "sql": ""})
    s = A.shape("sales", {}, p)
    assert (s["direction"], s["pace"]) == (direction, pace)


def test_conversion_shows_two_decimals():
    t = one(events("conversion by marketing channel mtd"), "table")
    assert all(re.fullmatch(r"\d+\.\d\d%", r["conversion"]) for r in t["rows"])


def test_api_streams_and_remembers_the_session(monkeypatch):
    monkeypatch.setattr(agent.llm, "available", lambda: False)
    monkeypatch.setattr(saved_answers, "_load", dict)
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
