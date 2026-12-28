"""The optional LLM client: limits, cost and fallback, without calling a model."""
from types import SimpleNamespace

import pytest

from retail_core import llm
from retail_core.privacy import masked, where


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in ("GEMINI_API_KEY", "GOOGLE_CLOUD_PROJECT", "K_SERVICE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm, "BUDGET", llm._Budget(3, 10, 0.01))
    monkeypatch.setattr(llm, "_client", None)


def fake_client(monkeypatch, text="ok", tokens=(1000, 100, 50), fail=False):
    def generate_content(**_):
        if fail:
            raise RuntimeError("boom")
        return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
            prompt_token_count=tokens[0], candidates_token_count=tokens[1], thoughts_token_count=tokens[2]))
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test")
    monkeypatch.setattr(llm, "_get_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))


def test_no_configuration_uses_the_fallback():
    assert llm.generate("q", lambda: "rules") == llm.LLMResult("rules", False, "no_key")
    with pytest.raises(llm.Unavailable):
        llm.chat(["q"], system="s")


def test_cost_counts_hidden_thinking_tokens(monkeypatch):
    fake_client(monkeypatch)
    _, usd = llm.chat(["q"], system="s", model="gemini-3.5-flash-lite")
    assert usd == pytest.approx((1000 * 0.30 + 150 * 2.50) / 1e6)
    assert llm.BUDGET.spent == pytest.approx(usd)


def test_daily_spend_stops_calls(monkeypatch):
    fake_client(monkeypatch)
    llm.BUDGET.settle(0.02)
    with pytest.raises(llm.Unavailable, match="daily_spend"):
        llm.chat(["q"], system="s")


def test_each_visitor_has_a_limit():
    assert [llm.BUDGET.allow("a") for _ in range(4)] == [True, True, True, False]
    assert llm.BUDGET.allow("b") and llm.BUDGET.refusal("a") == "rate_limited"


def test_the_whole_site_has_an_hourly_limit():
    now = [0.0]
    b = llm._Budget(99, 99, 1.0, per_hour=2, clock=lambda: now[0])
    assert b.allow("a")
    now[0] = 1800
    assert b.allow("b") and not b.allow("c") and b.refusal("c") == "hourly_limit"
    now[0] = 3600   # the first question is an hour old, the second is not
    assert b.allow("c") and not b.allow("d")
    assert b.hits["d"] == 0   # a refused question does not use up the visitor's own allowance


def test_a_spent_day_is_named_before_a_busy_hour():
    b = llm._Budget(99, 99, 0.01, per_hour=0)
    b.settle(0.02)
    assert not b.allow("a") and b.refusal("a") == "daily_spend"


def test_default_limits():
    b = llm._Budget()
    assert (b.per_ip, b.per_hour, b.usd) == (15, 25, 0.15)


def test_contact_details_are_masked_and_errors_are_located_without_their_message():
    assert masked("Ask jo.b" + "@mail.example.com or linkedin.com/in/jo-b about 1,200 units") == "Ask [removed] or [removed] about 1,200 units"
    try:
        raise ValueError("secret words")
    except ValueError as e:
        assert where(e).startswith("test_llm.py:") and "secret" not in where(e)


def test_failures_and_bad_json_fall_back(monkeypatch):
    fake_client(monkeypatch, text="not json")
    assert not llm.generate("q", lambda: {}, as_json=True).used_llm
    fake_client(monkeypatch, fail=True)
    assert llm.generate("q", lambda: "rules").value == "rules"


def test_visitor_address_cannot_be_forged_on_cloud_run(monkeypatch):
    forged = {"x-forwarded-for": "1.1.1.1, 9.9.9.9"}
    assert llm.visitor(forged, "10.0.0.1") == "10.0.0.1"  # not behind Google's proxy: ignore the header
    monkeypatch.setenv("K_SERVICE", "site")
    assert llm.visitor(forged, "10.0.0.1") == "9.9.9.9"


def test_one_ipv6_connection_counts_as_one_visitor(monkeypatch):
    monkeypatch.setenv("K_SERVICE", "site")
    seen = {llm.visitor({"x-forwarded-for": a}, None) for a in ("2001:db8:1:2::1", "2001:db8:1:2:ffff::9")}
    assert len(seen) == 1 and llm.visitor({"x-forwarded-for": "2001:db8:1:3::1"}, None) not in seen


def test_calls_at_the_same_moment_cannot_all_pass_the_spend_check(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    monkeypatch.setattr(llm, "BUDGET", llm._Budget(99, 99, 0.02))
    ready = Barrier(20)

    def go(_):
        ready.wait()
        return llm.BUDGET.hold()
    with ThreadPoolExecutor(20) as pool:
        assert sum(pool.map(go, range(20))) == 3   # 0.006 each against 0.02; a fourth would not fit
    for _ in range(3):
        llm.BUDGET.settle(0.001)
    assert llm.BUDGET.held == pytest.approx(0) and llm.BUDGET.hold()


def test_a_call_that_could_pass_the_limit_is_not_made(monkeypatch):
    fake_client(monkeypatch)
    most = llm.most_usd(llm.MODEL, ("s", ["q" * 9000], None, None), 1500)
    llm.BUDGET.settle(0.01 - most + 0.0001)
    with pytest.raises(llm.Unavailable, match="daily_spend"):
        llm.chat(["q" * 9000], system="s")


def test_a_call_that_timed_out_counts_as_spent(monkeypatch):
    class ReadTimeout(Exception):
        pass

    def slow(**_):
        raise ReadTimeout
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test")
    monkeypatch.setattr(llm, "_get_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=slow)))
    with pytest.raises(llm.Unavailable):
        llm.chat(["q"], system="s")
    assert llm.BUDGET.spent > 0.003 and llm.BUDGET.held == pytest.approx(0)


def test_a_failed_call_returns_the_money_it_held(monkeypatch):
    fake_client(monkeypatch, fail=True)
    with pytest.raises(llm.Unavailable):
        llm.chat(["q"], system="s")
    assert llm.BUDGET.held == 0
