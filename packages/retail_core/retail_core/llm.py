"""Optional Gemini client: spending limits, cost tracking and a deterministic fallback.

Two ways to connect, both without a key in the code:
- on Google Cloud, set GOOGLE_CLOUD_PROJECT and the service's own account is used (Vertex AI);
- elsewhere, set GEMINI_API_KEY.

`generate` never raises: if nothing is configured, a limit is reached or the call fails, the
caller's fallback is used. `chat` is for agents that call tools; it raises `Unavailable` and
the caller decides what to do. The demos never depend on the LLM.
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import json
import logging
import os
import subprocess
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# US dollars per million tokens (input, output), checked 2026-12-25. Unknown models are priced high on purpose.
PRICES = {"gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.8-flash": (1.50, 7.50)}
UNKNOWN_PRICE = (2.00, 12.00)


class Unavailable(Exception):
    """No model can be used right now. `reason` is safe to log."""

    def __init__(self, reason: str, maybe_billed: bool = False):
        super().__init__(reason)
        self.reason, self.maybe_billed = reason, maybe_billed


@dataclass
class LLMResult:
    value: Any
    used_llm: bool
    reason: str = ""


class _Budget:
    """Per-visitor daily limit, an hourly limit for the whole site, a daily number of questions and a daily spend limit.

    Kept in memory: the site runs as a single instance, and a restart only resets the day's count.
    The Google Cloud spend cap is the hard stop.
    """

    HOLD = 0.006   # dollars set aside for a call when its size isn't given

    def __init__(self, per_ip_per_day: int = 15, daily_cap: int = 800, daily_usd: float = 0.15, per_hour: int = 25,
                 clock: Callable[[], float] = time.monotonic):
        self.per_ip, self.cap, self.usd, self.per_hour, self.clock = per_ip_per_day, daily_cap, daily_usd, per_hour, clock
        self.recent: deque[float] = deque()   # when the last hour's questions were asked
        self.hits: Counter = Counter()
        self.day, self.today, self.spent, self.held = "", 0, 0.0, 0.0
        self.lock = threading.Lock()

    def _roll(self) -> None:
        day = time.strftime("%Y-%m-%d")
        if day != self.day:
            self.day, self.today, self.spent = day, 0, 0.0
            self.hits.clear()
        while self.recent and self.clock() - self.recent[0] >= 3600:
            self.recent.popleft()

    def _why_not(self, ip: str) -> str | None:
        if self.hits[ip] >= self.per_ip:
            return "rate_limited"
        if self.today >= self.cap or self.spent >= self.usd:
            return "daily_spend"
        return "hourly_limit" if len(self.recent) >= self.per_hour else None

    def allow(self, ip: str) -> bool:
        with self.lock:
            self._roll()
            if self._why_not(ip):
                return False
            self.hits[ip] += 1
            self.today += 1
            self.recent.append(self.clock())
            return True

    def refusal(self, ip: str) -> str:
        """Which limit stopped this visitor, for the log and the note on the page."""
        with self.lock:
            self._roll()
            return self._why_not(ip) or "rate_limited"

    def hold(self, usd: float = HOLD) -> bool:
        """Set money aside before a call, so calls made at the same moment can't all pass the check. `settle` returns it."""
        with self.lock:
            self._roll()
            if self.spent + self.held + usd > self.usd + 1e-9:   # the call must fit, so the day never ends over the limit
                return False
            self.held += usd
            return True

    def settle(self, usd: float = 0.0, held: float = HOLD) -> None:
        with self.lock:
            self._roll()
            self.held = max(0.0, self.held - held)
            self.spent += usd


BUDGET = _Budget(int(os.getenv("LLM_PER_IP_PER_DAY", "15")), int(os.getenv("LLM_DAILY_CAP", "800")),
                 float(os.getenv("LLM_DAILY_USD", "0.15")), int(os.getenv("LLM_PER_HOUR", "25")))
_client = None
_client_lock = threading.Lock()


def available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_CLOUD_PROJECT"))


def visitor(headers: Any, peer: str | None) -> str:
    """The visitor's address. Cloud Run appends the real one last; anything before it can be forged."""
    chain = [p.strip() for p in (headers.get("x-forwarded-for") or "").split(",") if p.strip()]
    address = chain[-1] if chain and os.getenv("K_SERVICE") else (peer or "unknown")
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    # One IPv6 connection owns a whole /64 block, so count the block. Otherwise each request could use a new address.
    return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else address


def _developer_credentials(gcloud: str):
    """For a developer's computer: borrow the signed-in gcloud account instead of storing a key."""
    from google.oauth2.credentials import Credentials

    def refresh(_request, scopes):
        token = subprocess.run([gcloud, "auth", "print-access-token"], capture_output=True, text=True, check=True,
                               timeout=60).stdout.strip()
        return token, dt.datetime.now(dt.UTC).replace(tzinfo=None) + dt.timedelta(minutes=45)

    token, expiry = refresh(None, None)
    return Credentials(token=token, expiry=expiry, refresh_handler=refresh, quota_project_id=os.environ["GOOGLE_CLOUD_PROJECT"])


def _get_client():
    global _client
    with _client_lock:
        if _client is None:
            from google import genai
            project = os.getenv("GOOGLE_CLOUD_PROJECT")
            if project:
                gcloud = os.getenv("LLM_LOCAL_GCLOUD")
                _client = genai.Client(vertexai=True, project=project, location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
                                       credentials=_developer_credentials(gcloud) if gcloud else None)
            else:
                _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        return _client


def cost_usd(model: str, response: Any) -> float:
    use = getattr(response, "usage_metadata", None)
    if use is None:
        return 0.0
    price_in, price_out = PRICES.get(model, UNKNOWN_PRICE)
    out = (use.candidates_token_count or 0) + (use.thoughts_token_count or 0)
    return ((use.prompt_token_count or 0) * price_in + out * price_out) / 1e6


def most_usd(model: str, sent: Any, max_tokens: int) -> float:
    """The most a call can cost: a token is at least about 2.5 bytes, and the answer (thinking included) stops at max_tokens."""
    price_in, price_out = PRICES.get(model, UNKNOWN_PRICE)
    return (len(repr(sent).encode()) / 2.5 * price_in + max_tokens * price_out) / 1e6


def chat(contents: list, *, system: str, tools: list | None = None, model: str | None = None, schema: Any = None,
         temperature: float = 0.0, timeout_s: float = 25.0, max_tokens: int = 1500) -> tuple[Any, float]:
    """One model call for an agent loop. Returns (response, cost in dollars).

    Call `BUDGET.allow(visitor)` once per question first; this only checks the day's spend.
    """
    if not available():
        raise Unavailable("not_configured")
    held = most_usd(model or MODEL, (system, contents, tools, schema), max_tokens)
    if not BUDGET.hold(held):
        raise Unavailable("daily_spend")
    usd = 0.0
    try:
        response = _call(contents, system, tools, model or MODEL, schema, temperature, timeout_s, max_tokens)
        usd = cost_usd(model or MODEL, response)
    except Unavailable as e:
        usd = held if e.maybe_billed else 0.0   # a call that timed out may still be charged
        raise
    finally:
        BUDGET.settle(usd, held)
    return response, usd


def _call(contents: list, system: str, tools: list | None, name: str, schema: Any, temperature: float, timeout_s: float, max_tokens: int) -> Any:
    from google.genai import types
    cfg = types.GenerateContentConfig(
        temperature=temperature, system_instruction=system, max_output_tokens=max_tokens, tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        response_mime_type="application/json" if schema else None, response_schema=schema,
        http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
    try:
        return _get_client().models.generate_content(model=name, contents=contents, config=cfg)
    except Exception as e:
        log.warning("model call failed: %s %s", type(e).__name__, getattr(e, "code", ""))  # the full text can hold request details
        timed_out = "timeout" in type(e).__name__.lower() or getattr(e, "code", None) in (408, 499, 504)
        raise Unavailable(f"error:{type(e).__name__}", maybe_billed=timed_out) from e


def generate(prompt: str, fallback: Callable[[], Any], *, system: str = "", as_json: bool = False,
             ip: str = "local", temperature: float = 0.2, timeout_s: float = 20.0) -> LLMResult:
    if not available():
        return LLMResult(fallback(), False, "no_key")
    if not BUDGET.allow(ip):
        return LLMResult(fallback(), False, BUDGET.refusal(ip))
    try:
        response, _ = chat([prompt], system=system or "You are a careful retail analyst.", temperature=temperature,
                           timeout_s=timeout_s)
        text = (response.text or "").strip()
        if not text:
            return LLMResult(fallback(), False, "empty")
        if as_json:
            text = text.removeprefix("```json").removeprefix("```").removesuffix("```")
            return LLMResult(json.loads(text), True)
        return LLMResult(text, True)
    except Unavailable as e:
        return LLMResult(fallback(), False, e.reason)
    except Exception as e:  # any other failure -> deterministic path
        log.warning("LLM fallback: %s", type(e).__name__)   # the text could hold what the visitor typed
        return LLMResult(fallback(), False, f"error:{type(e).__name__}")
