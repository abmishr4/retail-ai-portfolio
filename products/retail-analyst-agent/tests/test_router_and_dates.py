import sys
from pathlib import Path

import pytest

from analyst_agent import dates, router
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


@pytest.mark.parametrize("word", ["weekly", "monthly", "match", "sunday", "marketing"])
def test_typo_fixer_leaves_real_words_alone(word):
    assert dates.fix_typos(word) == word


def test_long_periods_are_clamped_and_not_compared_with_themselves():
    d = dates.resolve("last 400 weeks")
    assert str(d.period.start) == "2023-01-29" and "History starts" in d.note
    assert not has_ly(dates.resolve("last 60 weeks").period)  # this year and last year would overlap
    assert has_ly(dates.resolve("last 52 weeks").period)


def test_llm_output_is_checked_against_allowlists(monkeypatch):
    class R:
        value = {"kind": "kpi", "metric": "secret_metric", "dimension": "ssn", "period_phrase": "last week",
                 "filters": {"region": "West'; drop table lines --", "class": "Jackets", "nope": "x"}}

    monkeypatch.setattr(router.llm, "generate", lambda *a, **k: R())
    i = parse("zzz qqq")
    assert (i.metric, i.dimension, i.filters, i.parsed_by) == ("sales", None, {"class": "Jackets"}, "llm")
