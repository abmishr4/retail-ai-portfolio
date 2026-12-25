from datetime import date

from retail_core import fiscal, llm
from retail_core import formatting as f


def test_money_and_counts():
    assert f.money(1_234_567) == "$1.23M"
    assert f.money(30_000) == "$30K"
    assert f.money(12_345) == "$12.3K"
    assert f.money(1_500_000_000) == "$1.50B"
    assert f.money(-950.5) == "-$950.50"
    assert f.count(1452) == "1,452"
    assert f.count(20_000) == "20K"
    assert f.change(0.042) == "+4.2%"
    assert f.change(-0.579) == "-57.9%"
    assert f.bps(-0.0142) == "-142 bps"
    assert f.money(float("nan")) == "n/a"
    assert f.ratio(10, 0) is None


def test_periods_anchor_to_as_of():
    p = fiscal.resolve("yesterday")
    assert p.start == p.end == date(2026, 11, 28)
    assert (p.start - p.ly_start).days == 364
    w = fiscal.resolve("last_n_weeks", n=4)
    assert w.days == 28 and w.end == date(2026, 11, 28)  # as-of is a fiscal week end
    y = fiscal.resolve("ytd")
    assert y.start == date(2026, 2, 1)
    m = fiscal.resolve("mtd")
    assert m.start <= m.end


def test_llm_falls_back_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = llm.generate("hi", fallback=lambda: "deterministic")
    assert r.value == "deterministic" and not r.used_llm and r.reason == "no_key"
