"""Optional Gemini client with rate limits and a deterministic fallback.

Every caller passes a `fallback` callable. If no key is configured, the
budget is spent, or the call fails for any reason, the fallback result is
returned and `used_llm` is False. The demos never depend on the LLM.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable

log = logging.getLogger(__name__)
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


@dataclass
class LLMResult:
    value: Any
    used_llm: bool
    reason: str = ""


class _Budget:
    """Per-IP sliding-window limit plus a global daily cap."""

    def __init__(self, per_ip_per_hour: int = 30, daily_cap: int = 800):
        self.per_ip, self.cap = per_ip_per_hour, daily_cap
        self.hits: dict[str, deque] = defaultdict(deque)
        self.day, self.today = time.strftime("%Y-%m-%d"), 0
        self.lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        with self.lock:
            now = time.time()
            d = time.strftime("%Y-%m-%d")
            if d != self.day:
                self.day, self.today = d, 0
            q = self.hits[ip]
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) >= self.per_ip or self.today >= self.cap:
                return False
            q.append(now)
            self.today += 1
            return True


BUDGET = _Budget(int(os.getenv("LLM_PER_IP_PER_HOUR", "30")), int(os.getenv("LLM_DAILY_CAP", "800")))
_client = None


def available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def _get_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def generate(prompt: str, fallback: Callable[[], Any], *, system: str = "", as_json: bool = False,
             ip: str = "local", temperature: float = 0.2, timeout_s: float = 20.0) -> LLMResult:
    if not available():
        return LLMResult(fallback(), False, "no_key")
    if not BUDGET.allow(ip):
        return LLMResult(fallback(), False, "rate_limited")
    try:
        from google.genai import types
        cfg = types.GenerateContentConfig(
            temperature=temperature, system_instruction=system or None,
            response_mime_type="application/json" if as_json else None,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        resp = _get_client().models.generate_content(model=MODEL, contents=prompt, config=cfg)
        text = (resp.text or "").strip()
        if not text:
            return LLMResult(fallback(), False, "empty")
        return LLMResult(json.loads(text) if as_json else text, True)
    except Exception as e:  # any failure -> deterministic path
        log.warning("LLM fallback: %s", e)
        return LLMResult(fallback(), False, f"error:{type(e).__name__}")
