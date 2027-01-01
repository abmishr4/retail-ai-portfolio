"""The chat history: what each turn records, what it leaves out, and what visitors are told."""
import asyncio
import itertools
import json
import time

import pytest
from fastapi.testclient import TestClient

from analyst_agent import agent as analyst
from app.main import app
from ask_me import agent as home
from retail_core import llm, questions

ME, AN = "/api/me/ask", "/api/analyst/ask"
MAIL, LINK, CODE = "visitor" + "@mail.example.com", "linkedin.com/in/a-visitor", "a-long-test-code"
FULL = "We keep chats for 30 days to improve responses. Questions may be processed by Google Gemini. Please leave out personal information."
ADDRESS = (f"10.8.0.{n}" for n in itertools.count(1))   # one per test, or the rate limit refuses the later ones
KEYS = {"severity", "message", "agent", "conversation_id", "turn", "question", "answer", "outcome", "test"}


@pytest.fixture(autouse=True)
def no_gemini(monkeypatch):
    """Even with a key on this computer, these tests make no live call and leave the shared budget alone."""
    monkeypatch.setattr(llm, "available", lambda: False)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("LOG_QUESTIONS", "1")
    monkeypatch.setenv("TEST_DEVICE_CODE", CODE)


@pytest.fixture
def web():
    return TestClient(app, client=(next(ADDRESS), 1), raise_server_exceptions=False)


def kept(capsys) -> list[dict]:
    return [json.loads(x) for x in capsys.readouterr().out.splitlines() if '"chat turn"' in x]


def test_off_means_no_history_no_cookie_and_the_old_words(monkeypatch, capsys, web):
    monkeypatch.delenv("LOG_QUESTIONS", raising=False)
    for url in (ME, AN):
        assert "set-cookie" not in web.post(url, json={"question": "How were sales last week?"}).headers
    assert kept(capsys) == [] and "What the chats keep" not in web.get("/about-data/").text and "30 days" not in web.get("/").text


def choose(web, remember: str, origin: str = "http://testserver"):
    return web.post("/remember-browser", data={"remember": remember}, headers={"origin": origin}, follow_redirects=False)


def device(web, origin: str | None = "http://testserver", **form):
    return web.post("/test-device", data=form, headers={"origin": origin} if origin else {})


def talk(web, capsys) -> list[dict]:
    """Two turns with one chat and one with the other. Returns what was kept, and checks that chatting sets no cookie."""
    asks = [(ME, {"conversation": "a" * 32, "turn": 1}), (ME, {"conversation": "a" * 32, "turn": 2}), (AN, {"session_id": "b" * 32, "turn": 1})]
    for url, ids in asks:
        assert "set-cookie" not in web.post(url, json={"question": "How were sales last week?"} | ids, headers={"user-agent": "Secret phone"}).headers
    raw = capsys.readouterr().out
    assert "10.8.0." not in raw and "Secret phone" not in raw
    rows = [json.loads(x) for x in raw.splitlines() if '"chat turn"' in x]
    assert [(r["agent"], r["conversation_id"], r["turn"]) for r in rows] == [("Ask Abhishek", "a" * 32, 1), ("Ask Abhishek", "a" * 32, 2), ("Retail Analyst", "b" * 32, 1)]
    assert all(set(r) - {"reason", "browser_id"} == KEYS and r["answer"] for r in rows)
    return rows


def test_by_default_conversations_are_ordered_but_no_browser_is_known(on, capsys, web):
    rows = talk(web, capsys)
    assert not any("browser_id" in r for r in rows) and not any(r["test"] for r in rows) and not web.cookies
    assert "Remember this browser</button>" in web.get("/about-data/").text


def test_opting_in_shares_one_id_and_withdrawing_clears_it(on, capsys, web):
    r = choose(web, "yes")
    cookie = r.headers["set-cookie"].lower()
    assert r.status_code == 303 and r.headers["location"] == "/about-data/#chats"
    assert "httponly" in cookie and "samesite=lax" in cookie and "max-age=31536000" in cookie
    first = {x["browser_id"] for x in talk(web, capsys)}
    choose(web, "yes")   # a second click keeps the same ID
    assert len(first) == 1 and first == {x["browser_id"] for x in talk(web, capsys)}
    assert "Forget this browser</button>" in web.get("/about-data/").text
    assert "max-age=0" in choose(web, "no").headers["set-cookie"].lower() and not web.cookies
    assert not any("browser_id" in x for x in talk(web, capsys)) and "Remember this browser</button>" in web.get("/about-data/").text
    choose(web, "yes")
    assert first.isdisjoint({x["browser_id"] for x in talk(web, capsys)})   # a new ID, not linked to the old one


def test_only_the_visitor_can_choose(on, web, monkeypatch):
    for r in (choose(web, "yes", "https://elsewhere.example"), choose(web, "maybe"), web.post("/remember-browser", data={"remember": "yes"})):
        assert r.status_code == 400 and "set-cookie" not in r.headers
    monkeypatch.delenv("LOG_QUESTIONS")
    assert choose(web, "yes").status_code == 400


def test_my_device_is_left_out_with_or_without_recognition(on, capsys, web):
    device(web, code=CODE)
    rows = talk(web, capsys)
    assert all(r["test"] for r in rows) and not any("browser_id" in r for r in rows)
    choose(web, "yes")
    assert all(r["test"] and r["browser_id"] for r in talk(web, capsys))
    choose(web, "no")   # withdrawing does not remove the label
    assert all(r["test"] and "browser_id" not in r for r in talk(web, capsys))


def test_the_answer_is_what_was_shown(on, capsys, web):
    shown = {url: [json.loads(x) for x in web.post(url, json={"question": q}).text.splitlines()] for url, q in ((ME, "What have you built?"), (AN, "How were sales last week?"))}
    me, an = kept(capsys)
    assert me["answer"] == questions._clean(next(e["text"] for e in shown[ME] if e["type"] == "answer"))
    said = next(e for e in shown[AN] if e["type"] == "narrative")
    assert an["answer"].startswith(said["headline"]) and all(f["text"] in an["answer"] for f in said["findings"])


def test_outcomes(on, capsys, web, monkeypatch):
    def says(*events):
        return lambda *_a, **_k: iter(events)
    answer = {"type": "answer", "text": "Hi", "next": [], "links": [], "facts": []}
    for extra, want in (({"engine": "gemini"}, "live"), ({"engine": "rules"}, "rules"), ({"engine": "saved", "reason": "checks: it quoted secret words"}, "fallback")):
        monkeypatch.setattr(home, "run", says(answer | extra))
        web.post(ME, json={"question": "Q"})
        row, = kept(capsys)
        assert row["outcome"] == want and row["answer"] == "Hi" and "secret words" not in json.dumps(row)
    done = {"type": "done", "intent": None, "analyses": []}
    refused = {"type": "message", "text": "I can't answer that.", "refused": True, "suggestions": []}
    for extra, want in (({"engine": "gemini"}, "live"), ({"engine": "gemini", "saved": True}, "saved"), ({"engine": "rules"}, "rules"), ({"engine": "rules", "fallback": "daily_spend"}, "fallback")):
        monkeypatch.setattr(analyst, "run", says(refused, done | extra))
        web.post(AN, json={"question": "Q"})
        row, = kept(capsys)
        assert row["outcome"] == want and row["answer"] == "I can't answer that."


def test_errors_are_one_turn_each(on, capsys, web, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("secret words")
        yield
    monkeypatch.setattr(home, "run", broken)
    monkeypatch.setattr(analyst, "run", broken)
    with pytest.raises(RuntimeError):
        TestClient(app, client=(next(ADDRESS), 1)).post(ME, json={"question": "Hello"})
    web.post(AN, json={"question": "Hello"})
    me, an = kept(capsys)
    assert me["outcome"] == an["outcome"] == "error" and me["answer"] == "" and an["answer"].startswith("Something went wrong") and "secret words" not in json.dumps([me, an])


@pytest.mark.parametrize("url,module,events,seen", [
    (ME, home, [{"type": "status", "text": "Checking"}, {"type": "answer", "text": "Too late", "engine": "gemini"}], ""),
    (AN, analyst, [{"type": "narrative", "headline": "Sales fell.", "findings": [], "next": [], "notes": []}, {"type": "message", "text": "Too late"}], "Sales fell.")])
def test_a_visitor_who_leaves_is_one_interrupted_turn(on, capsys, monkeypatch, url, module, events, seen):
    def slow(*_a, **_k):
        yield events[0]
        time.sleep(.4)
        yield events[1]
    monkeypatch.setattr(module, "run", slow)
    body, step = json.dumps({"question": "Hello"}).encode(), iter([0])

    async def receive():
        if next(step, None) == 0:
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(.2)   # the first line has gone out; the second has not
        return {"type": "http.disconnect"}

    async def send(_message):
        pass
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST", "path": url, "raw_path": url.encode(), "query_string": b"",
             "root_path": "", "scheme": "http", "headers": [(b"content-type", b"application/json"), (b"host", b"testserver")], "client": (next(ADDRESS), 1), "server": ("testserver", 80)}
    asyncio.run(app(scope, receive, send))
    row, = kept(capsys)
    assert row["outcome"] == "interrupted" and row["answer"] == seen


def test_contact_details_are_masked_on_both_sides(on, capsys, web, monkeypatch):
    typed = f"Call +91 98765 43210 or (212) 555-0147, write {MAIL} or {LINK}"
    monkeypatch.setattr(home, "run", lambda *_a, **_k: iter([{"type": "answer", "text": typed, "engine": "rules"}]))
    web.post(ME, json={"question": typed})
    web.post(AN, json={"question": typed})
    rows = kept(capsys)
    assert len(rows) == 2 and not any(x in json.dumps(rows) for x in (MAIL, LINK, "98765", "555-0147"))
    text = "Sales 2026-11-01 2026-11-28 were $1,250,000.50 for SKU 100234, up 12.4%"
    assert questions._clean(text) == text


DATED = "2026-11-28 "
PHONES = ["212-555-0147", "212\u2014555\u20140147", "212\u00a0555\u00a00147", "212\u202f555\u202f0147", "212 - 555 - 0147", "212\u2011555\u20110147", "+91 9876-54-32 10",
          DATED + "212-555-0147", DATED + "(212) 555-0147", DATED + "98765 43210", DATED + "212\u2014555\u20140147"]


@pytest.mark.parametrize("url,module", [(ME, home), (AN, analyst)])
def test_a_phone_number_is_masked_however_it_is_written(on, capsys, web, monkeypatch, url, module):
    for n, phone in enumerate([*PHONES, "2026-11-28", "2026-11-01\u20142026-11-28"]):
        typed = f"Call me on {phone} about sales"
        said = {"type": "answer", "text": typed, "engine": "rules"} if url == ME else {"type": "message", "text": typed}
        monkeypatch.setattr(module, "run", lambda *_a, said=said, **_k: iter([said]))
        TestClient(app, client=(f"10.7.{len(url)}.{n}", 1)).post(url, json={"question": typed})
        row, = kept(capsys)
        want = f"Call me on {DATED if phone.startswith(DATED) else ''}[removed] about sales" if phone in PHONES else typed
        assert row["question"] == row["answer"] == want, ascii(phone)


def test_digits_on_separate_lines_are_not_one_number():
    assert questions._clean("orders 12345\n67890 lines") == "orders 12345\n67890 lines"


def test_the_work_page_preview_is_not_a_visitors_question(on, capsys, web):
    page = web.get("/work/").text
    assert "/api/analyst/example" in page and "/api/analyst/ask" not in page
    got = web.get("/api/analyst/example").json()
    assert any(e.get("kind") == "waterfall" for e in got["events"]) and kept(capsys) == []
    assert '"done"' in web.post(AN, json={"question": "Why sales fell"}).text
    row, = kept(capsys)
    assert row["question"] == "Why sales fell"


def test_only_my_own_page_can_change_the_test_label(on, capsys, web):
    device(web, code=CODE)
    for origin in ("https://elsewhere.example", "null", None):
        for form in ({"remove": "1"}, {"code": CODE}):
            r = device(web, origin, **form)
            assert r.status_code == 400 and "set-cookie" not in r.headers
        web.post(ME, json={"question": "What have you built?"})
        assert kept(capsys)[0]["test"] is True
    assert device(web, remove="1").status_code == 200
    web.post(ME, json={"question": "What have you built?"})
    assert kept(capsys)[0]["test"] is False


def test_a_logging_failure_leaves_the_chat_working(on, web, monkeypatch):
    monkeypatch.setattr(questions, "_clean", lambda _t: 1 / 0)
    assert '"answer"' in web.post(ME, json={"question": "What have you built?"}).text
    assert '"done"' in web.post(AN, json={"question": "How were sales last week?"}).text


def test_forged_ids_are_replaced(on, capsys, web):
    web.cookies.set("browser_id", "someone")
    web.post(ME, json={"question": "What have you built?", "conversation": "not an id"})
    row, = kept(capsys)
    assert "browser_id" not in row and questions.ID.fullmatch(row["conversation_id"])


def test_a_test_device_needs_the_code_and_can_be_undone(on, capsys, web, monkeypatch):
    def asked() -> bool:
        web.post(ME, json={"question": "What have you built?"})
        return kept(capsys)[0]["test"]
    web.cookies.set("test_device", "1")   # a guess at the label
    assert asked() is False
    web.cookies.clear()
    assert device(web, code="wrong").status_code == 403 and asked() is False
    page = device(web, code=CODE)
    assert "is a <b>test device" in page.text and CODE not in page.text + str(page.headers) and asked() is True
    web.post(AN, json={"question": "How were sales last week?"})
    assert kept(capsys)[0]["test"] is True
    monkeypatch.setenv("TEST_DEVICE_CODE", "another-long-code")   # a new code cancels old labels
    assert asked() is False
    monkeypatch.setenv("TEST_DEVICE_CODE", CODE)
    device(web, remove="1")
    assert asked() is False
    for unset in ("", "short"):
        monkeypatch.setenv("TEST_DEVICE_CODE", unset)
        assert web.get("/test-device").status_code == device(web, code=unset).status_code == 404
    assert not any("test-device" in web.get(p).text for p in ("/", "/work/", "/about-data/", "/analyst/", "/static/js/ui.js"))


def test_cookies_cover_every_address_of_the_site(on):
    for host, domain in (("https://work.abmishra.in", True), ("https://abmishra.in", True), ("https://portfolio.example.app", False), ("https://notabmishra.in", False)):
        cookie = choose(TestClient(app, base_url=host, client=(next(ADDRESS), 1)), "yes", host).headers["set-cookie"]
        assert ("Domain=abmishra.in" in cookie) is domain


@pytest.mark.parametrize("gemini", [True, False])
def test_the_words_match_the_settings(on, web, monkeypatch, gemini):
    monkeypatch.setattr(llm, "available", lambda: gemini)
    want = FULL if gemini else FULL.replace("Questions may be processed by Google Gemini. ", "")
    page = web.get("/about-data/").text
    assert all(web.get(p).text.count(want) == n for p, n in (("/", 2), ("/analyst/", 1)))   # beside both fields of the home page
    assert "30 days" not in web.get("/api/analyst/suggestions").json()["limits"]
    assert "Remember this browser (optional)" in page and "request logs" in page and ("processed by Google Gemini" in page) is gemini
