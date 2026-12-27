"""What stands between the public internet and the app: size limits, rate limits and browser protections.

Counters live in memory, which is enough because the site runs as one instance. They slow a careless or
malicious visitor; they don't stop a large distributed attack. The cloud spend caps bound that.
"""
from __future__ import annotations

import base64
import hashlib
import re
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

from retail_core.llm import visitor

MAX_BODY = 49_152          # a 6,000-character job post plus two earlier turns, in any alphabet
PER_MINUTE = {"ask": 12, "api": 180, "all": 900}   # generous: people in one office share an address
ASKS_AT_ONCE = 2


def policy(pages: Iterable[Path]) -> str:
    """Only our own scripts run. Each page's inline script is allowed by its fingerprint, so injected ones are not."""
    prints = set()
    for page in pages:   # read_text turns Windows line endings into the ones a browser fingerprints
        for script in re.findall(r"<script>(.*?)</script>", page.read_text(encoding="utf-8"), re.S):
            prints.add("'sha256-" + base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() + "'")
    return "; ".join([
        "default-src 'self'", f"script-src 'self' https://cdn.plot.ly {' '.join(sorted(prints))}",
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com", "font-src 'self' https://fonts.gstatic.com",
        "img-src 'self' data: blob:", "connect-src 'self'", "object-src 'none'", "base-uri 'none'",
        "form-action 'self'", "frame-ancestors 'none'"])


class Guard:
    def __init__(self, app, pages: Iterable[Path] = (), clock=time.monotonic):
        self.app, self.clock = app, clock
        self.headers = {
            "Content-Security-Policy": policy(pages), "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
            "Referrer-Policy": "strict-origin-when-cross-origin", "Strict-Transport-Security": "max-age=31536000",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()"}
        self.minute, self.seen, self.asking = 0, Counter(), Counter()

    def _over(self, who: str, kinds: list[str]) -> bool:
        minute = int(self.clock() // 60)
        if minute != self.minute:   # also keeps the counter from growing without end
            self.minute, self.seen = minute, Counter()
        for kind in kinds:
            self.seen[who, kind] += 1
        return any(self.seen[who, kind] > PER_MINUTE[kind] for kind in kinds)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def protected(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in self.headers.items():
                    headers.setdefault(name, value)
            await send(message)

        async def refuse(status: int, text: str, **headers):
            await JSONResponse({"detail": text}, status, headers=headers)(scope, receive, protected)

        headers, path = Headers(scope=scope), scope["path"]
        who = visitor(headers, (scope.get("client") or [None])[0])
        ask = scope["method"] == "POST" and path.rstrip("/").endswith("/ask")
        kinds = ["all"] + ["api"] * path.startswith("/api/") + ["ask"] * ask
        if self._over(who, kinds):
            return await refuse(429, "Too many requests. Please wait a minute and try again.", **{"Retry-After": "60"})
        if ask and self.asking[who] >= ASKS_AT_ONCE:
            return await refuse(429, "Please wait for your earlier question to finish.", **{"Retry-After": "5"})

        if not ask:
            return await self._pass(scope, receive, protected, refuse)
        self.asking[who] += 1   # counted before the body is read, or slow uploads could all slip past the check
        try:
            await self._pass(scope, receive, protected, refuse)
        finally:
            self.asking[who] -= 1
            if not self.asking[who]:
                del self.asking[who]

    async def _pass(self, scope, receive, send, refuse):
        if scope["method"] in ("GET", "HEAD"):
            return await self.app(scope, receive, send)
        body = b""   # read here, so an oversized body never reaches the app
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return None
            body += message.get("body", b"")
            if len(body) > MAX_BODY:
                return await refuse(413, "That request is too large.")
            if not message.get("more_body"):
                break
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)
