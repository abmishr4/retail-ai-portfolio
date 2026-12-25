import sys
from pathlib import Path

import pytest

from analyst_agent import dates
from analyst_agent.analysis import has_ly
from analyst_agent.router import parse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from run_eval import score  # noqa: E402


def test_question_set_accuracy():
    res = score()
    misses = [(r["q"], r["miss"]) for r in res if r["miss"]]
    assert len(res) >= 40
    assert 1 - len(misses) / len(res) >= 0.95, misses


def test_every_unsafe_or_out_of_scope_question_is_refused():
    bad = [r for r in score() if r["kind"] == "refuse" and r["miss"]]
    assert not bad


@pytest.mark.parametrize("q", ["What was our return rate on Footwear?", "How much did we refund last month?", "Did page speed hurt conversion last week?",
                               "Which associates sold the most last month?", "Sales per hour by store last week"])
def test_data_that_does_not_exist_is_refused(q):
    assert parse(q).kind == "refuse"


def test_returning_customers_are_not_product_returns():
    assert parse("How many returning customers did we have last month?").kind == "customer"


@pytest.mark.parametrize("word", ["weekly", "monthly", "match", "sunday", "marketing"])
def test_typo_fixer_leaves_real_words_alone(word):
    assert dates.fix_typos(word) == word


def test_long_periods_are_clamped_and_not_compared_with_themselves():
    d = dates.resolve("last 400 weeks")
    assert str(d.period.start) == "2023-01-29" and "History starts" in d.note
    assert not has_ly(dates.resolve("last 60 weeks").period)  # this year and last year would overlap
    assert has_ly(dates.resolve("last 52 weeks").period)


def test_product_breakdown_after_a_traffic_answer_switches_to_sales():
    last = parse("How is email traffic trending over the last 6 weeks?")
    i = parse("Break it down by class", last)
    assert (i.kind, i.metric, i.dimension) == ("breakdown", "sales", "class") and "no product" in i.notes[0]


def test_since_a_month_runs_to_today():
    for q, start, end in [("sales since october", "2026-10-04", "2026-11-28"), ("sales in october", "2026-10-04", "2026-10-31"),
                          ("sales since the start of october", "2026-10-04", "2026-11-28"), ("sales since q3", "2026-08-02", "2026-11-28"),
                          ("margin since mid-October", "2026-10-15", "2026-11-28"), ("margin since late October", "2026-10-21", "2026-11-28"),
                          ("sales since October 9th", "2026-10-09", "2026-11-28"), ("sales since December 5", "2025-12-05", "2026-11-28"),
                          ("sales since mid October 2025", "2025-10-15", "2026-11-28")]:
        p = dates.resolve(q).period
        assert (str(p.start), str(p.end)) == (start, end), q
    assert dates.resolve("sales since February 30").phrase is None


@pytest.mark.parametrize("words, start, end", [
    ("sales on October 15, 2026", "2026-10-15", "2026-10-15"), ("sales on Oct 15", "2026-10-15", "2026-10-15"),
    ("sales on the 15th of october 2025", "2025-10-15", "2025-10-15"), ("sales on 15 Sept.", "2026-09-15", "2026-09-15"),
    ("sales on 2026-10-15", "2026-10-15", "2026-10-15"), ("sales on 10/15/2026", "2026-10-15", "2026-10-15"),
    ("sales for December 24", "2025-12-24", "2025-12-24"),   # not here yet this year
    ("sales from October 1 to October 15", "2026-10-01", "2026-10-15"), ("sales Oct 1-15", "2026-10-01", "2026-10-15"),
    ("sales between Oct 28 and Nov 3, 2026", "2026-10-28", "2026-11-03"), ("sales December 20 to January 5", "2025-12-20", "2026-01-05"),
    ("sales since Oct 9", "2026-10-09", "2026-11-28"), ("sales since 2026-10-09", "2026-10-09", "2026-11-28")])
def test_a_named_day_is_that_day_and_not_its_month(words, start, end):
    p = dates.resolve(words).period
    assert (str(p.start), str(p.end)) == (start, end)


@pytest.mark.parametrize("words", ["sales on February 30, 2026", "sales on December 25, 2026", "sales on October 15, 2019", "sales October 20, 2026 to October 10, 2026"])
def test_a_day_without_data_is_said_so(words):
    d = dates.resolve(words)
    assert d.phrase is None and "no data" in d.note


def test_a_month_is_still_a_month():
    whole = dates.resolve("sales in october").period
    assert whole.days >= 28 and dates.resolve("sales in October 2026").period == whole
    assert dates.resolve("sales vs 5% growth in october").period == whole
    assert "only" in dates.resolve("compare October 15 with October 3").note
