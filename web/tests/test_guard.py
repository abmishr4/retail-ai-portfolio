"""The site is public: anyone can read it, nobody can flood it, and nothing they send comes back as code."""
import asyncio
import base64
import hashlib
import re
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.responses import PlainTextResponse

from app import guard, main

client = TestClient(main.app, client=("10.9.9.7", 1), raise_server_exceptions=False)   # its own address, so questions from other tests do not use up its limit


def site(**kw):
    """A small app behind its own guard, with a clock the test controls."""
    now = [0.0]
    g = guard.Guard(PlainTextResponse("ok"), clock=lambda: now[0], **kw)
    return TestClient(g), g, now


def test_visitors_can_read_but_not_change_anything():
    spec = client.get("/openapi.json").json()["paths"]
    writes = [(path, m) for path, ops in spec.items() for m in ops if m != "get"]
    assert writes == [("/api/analyst/ask", "post"), ("/api/me/ask", "post")]


@pytest.mark.parametrize("kind, call", [("ask", lambda c: c.post("/api/analyst/ask")), ("api", lambda c: c.get("/api/x")), ("all", lambda c: c.get("/"))])
def test_a_fast_visitor_is_slowed_then_let_back_in(kind, call):
    c, _, now = site()
    codes = Counter(call(c).status_code for _ in range(guard.PER_MINUTE[kind] + 5))
    assert codes == {200: guard.PER_MINUTE[kind], 429: 5}
    now[0] = 60
    assert call(c).status_code == 200


def test_one_visitor_does_not_use_up_anothers_limit(monkeypatch):
    monkeypatch.setenv("K_SERVICE", "site")
    c, _, _ = site()
    for i in range(guard.PER_MINUTE["ask"] + 1):   # a new forged address each time doesn't help
        last = c.post("/api/analyst/ask", headers={"x-forwarded-for": f"1.1.1.{i}, 9.9.9.9"})
    assert last.status_code == 429
    assert c.post("/api/analyst/ask", headers={"x-forwarded-for": "8.8.8.8"}).status_code == 200


def test_questions_at_the_same_time_are_limited():
    async def run():
        gate, codes = asyncio.Event(), []

        async def slow(scope, receive, send):
            await gate.wait()
            await PlainTextResponse("ok")(scope, receive, send)
        g = guard.Guard(slow)
        scope = {"type": "http", "method": "POST", "path": "/api/analyst/ask", "headers": [], "client": ("1.2.3.4", 1)}

        async def receive():
            return {"type": "http.request", "body": b"{}"}

        async def send(m):
            if m["type"] == "http.response.start":
                codes.append(m["status"])
        jobs = [asyncio.create_task(g(scope, receive, send)) for _ in range(5)]
        await asyncio.sleep(0.01)
        gate.set()
        await asyncio.gather(*jobs)
        return codes, g.asking
    codes, left = asyncio.run(run())
    assert Counter(codes) == {200: guard.ASKS_AT_ONCE, 429: 3} and not left


def test_large_and_broken_bodies_are_refused_without_an_echo():
    big = client.post("/api/analyst/ask", content=b'{"question":"' + b"a" * 200_000 + b'"}')
    chunked = client.post("/api/analyst/ask", content=(b"a" * 9000 for _ in range(7)))
    assert big.status_code == chunked.status_code == 413
    broken = client.post("/api/analyst/ask", content=b'{"question":"SECRET\\ud800"}', headers={"content-type": "application/json"})
    long = client.post("/api/analyst/ask", json={"question": "SECRET" * 100})
    assert broken.status_code == long.status_code == 422
    assert "SECRET" not in broken.text + long.text


def test_only_our_own_scripts_can_run():
    for path in ["/", *(f"/{p.slug}/" for p in main.PRODUCTS)]:
        r = client.get(path)
        rules = r.headers["content-security-policy"]
        scripts = re.search(r"script-src ([^;]*)", rules)[1]
        assert "unsafe" not in scripts and "frame-ancestors 'none'" in rules
        for body in re.findall(r"<script>(.*?)</script>", r.text.replace("\r\n", "\n"), re.S):
            assert base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() in scripts, path
        assert not re.search(r"<[^>]+ on[a-z]+=", r.text), path   # inline handlers would be blocked
    assert not re.search(r"<[^>]+ on[a-z]+=", client.get("/static/js/ui.js").text)
    assert r.headers["x-content-type-options"] == "nosniff" and "strict-transport-security" in r.headers


def test_files_outside_the_site_are_not_served():
    for path in ("/static/%2e%2e/app/main.py", "/analyst/..%2fapi.py", "/data/ground_truth.json", "/.git/config", "/static/..%5capp%5cmain.py"):
        assert client.get(path).status_code == 404, path


def test_the_api_browser_is_off_on_the_public_site():
    source = Path(main.__file__).read_text(encoding="utf-8")
    assert "openapi_url=None if PUBLIC" in source and "docs_url=None if PUBLIC" in source


def test_slow_uploads_count_while_they_arrive():
    async def run():
        gate, codes = asyncio.Event(), []
        g = guard.Guard(PlainTextResponse("ok"))
        scope = {"type": "http", "method": "POST", "path": "/api/analyst/ask", "headers": [], "client": ("1.2.3.4", 1)}

        async def receive():
            await gate.wait()
            return {"type": "http.request", "body": b"{}"}

        async def send(m):
            if m["type"] == "http.response.start":
                codes.append(m["status"])
        jobs = [asyncio.create_task(g(scope, receive, send)) for _ in range(5)]
        await asyncio.sleep(0.01)
        gate.set()
        await asyncio.gather(*jobs)
        return codes
    assert Counter(asyncio.run(run())) == {200: guard.ASKS_AT_ONCE, 429: 3}
