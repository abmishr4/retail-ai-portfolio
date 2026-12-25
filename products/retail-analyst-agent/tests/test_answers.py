"""Answers are checked against independent SQL on the raw tables and against the planted truth."""
import json
import re
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from analyst_agent import agent, answer, dates, saved_answers, tools
from analyst_agent import analysis as A
from analyst_agent.dataset import retailer
from analyst_agent.router import parse
from analyst_agent.semantic import DIMENSIONS, METRICS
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


def test_number_tracing_reads_the_direction():
    facts = '{"Change": "-12.4%", "Change in dollars": "-$5,210", "margin": "+142 bps", "orders": "1,204", "sales": "$36.7K"}'
    for text in ("Sales were down 12.4%.", "Sales fell by about 12%.", "A decline of 12.4%.", "Sales were 12.4% lower.", "A 12.4% sales decline.",
                 "Sales moved -12.4%.", "Sales moved \u221212.4%.", "The change was 12.4%.", "Sales lost $5,210.", "Down $5,210 (12.4%).",
                 "Margin rose 142 bps.", "Sales fell to $36.7K.", "Orders are up to 1,204.", "Sales fell 12.4% to $36.7K on 1,204 orders.",
                 "Sales of $36.7K, down 12.4%.", "$36.7K down 12.4%", "Sales fell in the West, with 1,204 orders."):
        assert not untraced(text, facts), text
    for text in ("Sales were up 12.4%.", "Sales rose by about 12%.", "Growth of 12.4%.", "Sales were 12.4% higher.", "A 12.4% sales increase.",
                 "Sales moved +12.4%.", "Sales gained $5,210.", "+$5,210", "Margin fell 142 bps.", "Margin moved -142 bps.", "Sales rose an impressive 12.4%.",
                 "Sales increased in the West by 12.4%.", "Down +12.4%.", "Up -12.4%.", "Sales were 12.4% above last year.", "up 12.4% to $36.7K",
                 "12.4% year-over-year growth"):
        assert untraced(text, facts), text
    assert untraced("Down 12.4%.", "Sales grew 12.4%.") and not untraced("Up 12.4%.", "Sales grew 12.4%.")
    assert untraced("Down 12.4%.", "Share: 12.4%")                       # a level is not a decline
    assert not untraced("Between 5%-6% of sales", "5% and 6%")            # a range is not a minus sign


def test_number_tracing_reads_labels_and_spaced_signs():
    facts = "Change: -12.4%, change in dollars -$5,210, margin +142 bps, orders 1,204"
    for text in ("Sales growth: 12.4%", "Sales growth (YoY): 12.4%", "Sales growth vs last year: 12.4%", "| Sales growth | 12.4% |",
                 "Sales growth \u2014 12.4%", "Sales changed by + 12.4%", "Sales changed by + $5,210", "Margin moved by - 142 bps",
                 "Margin moved \u2212 142 bps", "Decline: 142 bps", "+ 12.4%"):
        assert untraced(text, facts), text
    for text in ("Sales growth: -12.4%", "Sales growth: - 12.4%", "Sales changed by - 12.4%", "Sales decline: 12.4%", "Change: 12.4%",
                 "Sales changed by - $5,210", "Margin moved by + 142 bps", "West - 12.4%", "Growth: see below.\n- 1,204 orders"):
        assert not untraced(text, facts), text


def test_a_short_pick_trend_question_gets_the_weekly_answer():
    for q in ("weekly short-pick rate trend over the last 6 weeks", "How is the short-pick rate trending over the last 6 weeks?"):
        assert parse(q).kind == "trend", q
        evs = events(q)
        assert evs[-1]["analyses"][0]["tool"] == "get_trend" and "week" in one(evs, "narrative")["headline"], q
    assert parse("What was the short-pick rate last week?").kind == "fulfillment"


def test_ranking_by_change_without_a_year_before():
    for q in ("Which brands grew the most in February 2023?", "Which brands declined the most in February 2023?"):
        evs = events(q)
        n, rows = one(evs, "narrative"), one(evs, "table")["rows"]
        assert evs[-1]["analyses"][0]["start"] == "2023-01-29", q
        assert "had the highest sales" in n["headline"] and "ranks by size" in n["notes"][-1]
        top = db.query("""select p.brand from fact_order_lines l join dim_product p using (sku_id)
                          where l.order_date between date '2023-01-29' and date '2023-02-25' group by 1 order by sum(l.sales) desc limit 1""")
        assert rows[0]["member"] == top.brand[0]


def test_a_named_year_is_respected():
    assert str(dates.resolve("february 2024").period.start) == "2024-02-04"
    assert dates.resolve("january 2025").period.label.endswith("FY2024") and dates.resolve("q3 2025").period.label == "Q3 FY2025"
    gone = dates.resolve("march 2019")
    assert gone.phrase is None and "no data for march 2019" in gone.note


@pytest.mark.parametrize(("text", "start", "end"), [
    ("sales on black friday 2025", "2025-11-28", "2025-11-28"), ("2024 black friday sales", "2024-11-29", "2024-11-29"),
    ("sales on black friday", "2026-11-27", "2026-11-27"), ("sales in q2 fy2025", "2025-05-04", "2025-08-02"),
    ("fy2025 q2 sales", "2025-05-04", "2025-08-02"), ("2025 q2 sales", "2025-05-04", "2025-08-02")])
def test_a_named_year_is_kept_with_its_event_or_quarter(text, start, end):
    p = dates.resolve(text).period
    assert (str(p.start), str(p.end)) == (start, end)


def test_fiscal_years_alone_months_and_missing_years():
    assert dates.resolve("sales in fy2025").period.label == "FY2025"
    assert "October" in dates.resolve("october fy2025").period.label and "2025" in dates.resolve("october fy2025").period.label
    for gone in ("black friday 2019", "fy2035 sales", "q2 fy2019"):
        assert "no data for" in dates.resolve(gone).note, gone


def test_short_picks_in_stores_say_they_cover_online_orders():
    n = one(events("What was the short-pick rate in stores last week?"), "narrative")
    assert any("online orders" in x for x in n["notes"])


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


def _weekly(monkeypatch, values):
    p = dates.resolve(f"last {len(values)} weeks").period
    weeks = [str(p.start + timedelta(days=7 * k)) for k in range(len(values))]
    monkeypatch.setattr(A, "daily", lambda *a, **k: {"dates": weeks, "ty": values, "ly": [], "sql": "", "weekly": True})
    return p, weeks


def test_a_zero_week_stays_in_the_trend(monkeypatch):
    p, weeks = _weekly(monkeypatch, [0.02, 0.0, 0.01])
    s = A.shape("short_pick_rate", {}, p)
    assert [w["ty"] for w in s["weeks"]] == [0.02, 0.0, 0.01]
    assert (s["direction"], s["pace"]) == ("down", "reversing") and s["biggest"]["week"] == weeks[1] and s["biggest"]["to"] == 0
    n = one(events("short-pick rate trend over the last 3 weeks"), "narrative")
    assert "from 2.0% to 1.0%" in n["headline"] and "the latest week moved back up" in n["headline"]
    a = answer.Answer(parse("sales trend last 3 weeks"))
    a.i.metric = "short_pick_rate"
    a.trend()
    assert "from 2.0% to 1.0%" in a.headline and "the latest week moved back up" in a.headline and "to 0.0%" in a.findings[0]["text"], n
    for values in ([0.0, 0.0, 0.0], [0.0, 0.02, 0.01]):  # starting from zero is not an error
        p, _ = _weekly(monkeypatch, values)
        assert A.shape("short_pick_rate", {}, p)["change"] is None
        a.findings = []
        a.trend()
        assert "None" not in a.headline
    p, _ = _weekly(monkeypatch, [0.02, None, 0.01])  # nothing to measure: no claim about weeks that do not follow each other
    assert A.shape("short_pick_rate", {}, p) is None


def test_a_week_without_sales_is_zero():
    p = dates.resolve("last 13 weeks").period
    f = {"class": "Snow Tools", "store": db.scalar("select min(store_name) from dim_store")}
    if f["class"] not in A.hierarchy()["class"].tolist():
        f["class"] = A.hierarchy()["class"].iloc[0]
    d = A.daily("units", f, p, weekly=True)
    assert len(d["dates"]) == 13 and None not in d["ty"]
    assert sum(d["ty"]) == (A.totals(f, p, ["units"])["metrics"]["units"]["ty"] or 0)
    assert None in A.daily("aur", f, p, weekly=False)["ty"]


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


def test_opening_the_page_never_calls_the_model(monkeypatch):
    def called(*a, **k):
        raise AssertionError("the model was called")

    monkeypatch.setattr(agent.llm, "available", lambda: True)
    monkeypatch.setattr(agent.llm, "chat", called)
    c = TestClient(app)
    c.get("/api/analyst/suggestions")
    got = c.get("/api/analyst/example").json()
    kinds = [e["type"] for e in got["events"]]
    assert got["question"] == answer.STARTERS[0] and {"narrative", "tiles", "chart", "done"} <= set(kinds) and "suggestions" not in kinds


@pytest.mark.parametrize("dimension", list(DIMENSIONS))
def test_every_split_adds_up_to_its_own_total(dimension):
    a = tools.call(retailer(), "break_down", {"metric": "sales", "dimension": dimension, "period": "last 4 weeks"}).answer
    assert a.checks and all(c["ok"] for c in a.checks)
