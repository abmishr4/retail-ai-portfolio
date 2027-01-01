"""A private history of both chats: what was asked, what was answered, and which browser came back.

LOG_QUESTIONS=1 turns on the history and the words that tell visitors about it, so one never runs without the other.
Each turn is one line of JSON on standard output, which Cloud Run files under the project's own logs.

By default a turn carries only its conversation's number. A browser is recognized across visits only if the visitor
turns that on: the cookie holding its random ID is both the ID and the consent. It is a browser profile, not a person.
IP addresses are never written here; the rate limits use them separately.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import uuid
from collections.abc import Iterator

from starlette.requests import Request
from starlette.responses import Response, StreamingResponse

from .privacy import masked

log = logging.getLogger("questions")
SITE = "abmishra.in"   # its cookies are shared by every address under it, so a browser keeps one number on all of them
BROWSER, TEST, YEAR = "browser_id", "test_device", 365 * 86400
ID = re.compile(r"[0-9a-f]{32}")
DASH = r"\-\u2010-\u2015\u2212"   # the keyboard's hyphen, and the longer dashes that phones and documents put in its place
PHONE = re.compile(rf"(?<![\w.,${DASH}])\+?\(?\d(?:(?:[^\S\r\n]|[.(){DASH}]){{0,3}}\d){{9,14}}(?![\w{DASH}])")   # any space, but never across lines
DATE = re.compile(rf"((?<!\d)(?:19|20)\d\d[{DASH}](?:0[1-9]|1[0-2])[{DASH}](?:0[1-9]|[12]\d|3[01])(?!\d))")
LONGEST = 8000


# ---- settings, and what visitors are told about them ----
def enabled() -> bool:
    return os.getenv("LOG_QUESTIONS", "").strip() == "1"


def notice(gemini: bool) -> str:
    """The line beside each chat. It follows the settings, so it never claims something this deployment does not do."""
    if enabled():
        return "We keep chats for 30 days to improve responses. " + ("Questions may be processed by Google Gemini. " if gemini else "") + "Please leave out personal information."
    return "Questions go to Google, so leave out anything private." if gemini else ""


def kept(live: bool) -> str:
    """The few words that stay beside a chat; the whole notice is one tap away."""
    return ("" if live else "Saved answers · ") + ("Chats kept for 30 days · " if enabled() else "")


def more() -> str:
    """A link to the fuller explanation, which exists only while chats are kept."""
    return ' <a href="/about-data/#chats">More about privacy</a>' if enabled() else ""


def privacy(gemini: bool, remembered: bool = False) -> str:
    """The fuller explanation on the About the data page, with the one switch that lets a browser be recognized."""
    if not enabled():
        return ""
    state, choice, button = ("<b>On.</b> This browser is remembered in both chats.", "no", "Forget this browser") if remembered else (
        "<b>Off.</b> This browser is not remembered.", "yes", "Remember this browser")
    return f"""<h2 id="chats">What the chats keep</h2>
  <p>I keep chat questions and answers for 30 days, to improve the responses. Email addresses, phone numbers and LinkedIn links are masked first.{' Questions may be processed by Google Gemini.' if gemini else ''}</p>
  <p>Each conversation gets a random number, so I can read its questions in order. The number is gone when you close or reload the page. The chat history does not link your conversations to each other unless you choose that below.</p>
  <h3>Remember this browser (optional)</h3>
  <p>This helps me see when someone returns with more questions. It keeps a random ID in a cookie for up to a year and adds it to your chats with Ask Abhishek and the Retail Analyst, on every address of this site. It shows that the same browser came back, not who you are.</p>
  <p>You can turn it off here at any time, which deletes the ID from this browser. Chats already saved with it stay until their 30 days are up.</p>
  <form method="post" action="/remember-browser"><p role="status">{state}</p><button class="btn ghost" name="remember" value="{choice}">{button}</button></form>
  <p style="margin-top:24px">The chat history leaves out your IP address and browser type. Google Cloud, which hosts this site, keeps its own request logs. Those record the IP address, browser type, page and time of each visit, also for 30 days.</p>"""


# ---- who is asking: a browser, and whether it is one of mine ----
def new_id() -> str:
    return uuid.uuid4().hex


def _label() -> str:
    """What a test device carries. It depends on the private code, so nobody can label a browser without it."""
    code = os.getenv("TEST_DEVICE_CODE", "").strip()
    return hmac.new(code.encode(), b"test device", hashlib.sha256).hexdigest() if len(code) >= 12 else ""


def can_label() -> bool:
    return bool(_label())


def right_code(typed: str) -> bool:
    return can_label() and hmac.compare_digest(typed.strip().encode(), os.environ["TEST_DEVICE_CODE"].strip().encode())


def is_test(request: Request) -> bool:
    return can_label() and hmac.compare_digest(request.cookies.get(TEST, "").encode(), _label().encode())


def set_cookie(response: Response, request: Request, name: str, value: str, age: int = YEAR) -> None:
    host = request.url.hostname or ""
    response.set_cookie(name, value, max_age=age, httponly=True, samesite="lax", secure=bool(os.getenv("K_SERVICE")),
                        domain=SITE if host == SITE or host.endswith("." + SITE) else None)


def remembered(request: Request) -> str | None:
    """The browser's ID, if the visitor has turned recognition on."""
    known = request.cookies.get(BROWSER, "")
    return known if enabled() and ID.fullmatch(known) else None


def remember(response: Response, request: Request, on: bool) -> None:
    """Turning it on again after turning it off gives a new ID, so the two periods are not linked."""
    set_cookie(response, request, BROWSER, (remembered(request) or new_id()) if on else "", YEAR if on else 0)


def label_device(response: Response, request: Request, on: bool) -> None:
    set_cookie(response, request, TEST, _label() if on else "", YEAR if on else 0)


# ---- one turn ----
def _clean(text: str) -> str:
    """Contact details out, dates kept. Splitting at the dates means one beside a phone number can't hide it."""
    parts = DATE.split(masked(text))   # text, date, text, date, text
    return "".join(p if i % 2 else PHONE.sub("[removed]", p) for i, p in enumerate(parts))[:LONGEST]


class Turn:
    """One question and what the visitor was shown. Until the answer has been sent in full, it counts as interrupted."""

    def __init__(self, agent: str, question: str, request: Request, conversation: str | None, order: int):
        self.agent, self.question, self.order = agent, question, order
        self.browser = remembered(request)
        self.conversation = conversation if conversation and ID.fullmatch(conversation) else new_id()
        self.test, self.shown, self.outcome, self.reason, self.saved = is_test(request), [], "interrupted", None, False

    def show(self, *text: str) -> None:
        """Text that has reached the visitor."""
        self.shown += [t for t in text if t]

    def end(self, outcome: str, reason: str | None = None) -> None:
        """live, saved, rules, fallback or error. Only the first part of a reason is kept: the rest can quote an answer."""
        self.outcome, self.reason = outcome, reason.split(":")[0] if reason else None

    def save(self) -> None:
        """Written once. A failure here is noted and never reaches the visitor."""
        if self.saved or not enabled():
            return
        self.saved = True
        try:
            line = {"severity": "INFO", "message": "chat turn", "agent": self.agent, **({"browser_id": self.browser} if self.browser else {}), "conversation_id": self.conversation,
                    "turn": self.order, "question": _clean(self.question), "answer": _clean("\n".join(self.shown)), "outcome": self.outcome, "test": self.test}
            print(json.dumps(line | ({"reason": self.reason} if self.reason else {}), ensure_ascii=False), flush=True)
        except Exception as e:
            log.warning("chat turn not saved: %s", type(e).__name__)   # the text could hold what the visitor typed


class Stream(StreamingResponse):
    """A streamed answer that saves its turn when the stream ends, whether it finished, failed or the visitor left."""

    def __init__(self, lines: Iterator[str], turn: Turn):
        super().__init__(lines, media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"})
        self.turn = turn

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.turn.save()
