"""HTTP interface: a streaming /ask endpoint (newline-delimited JSON) plus suggestions."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from retail_core import db, llm, questions
from retail_core.privacy import masked, where

from . import agent, answer, data, saved_answers
from .router import Intent

router = APIRouter()
log = logging.getLogger("analyst")


class Sessions:
    """Last intent and last three questions per session, in memory: capped in size and expired after 2 hours."""

    def __init__(self, cap: int = 500, ttl_s: int = 7200):
        self.cap, self.ttl, self.d, self.lock = cap, ttl_s, OrderedDict(), threading.Lock()

    def get(self, sid: str) -> tuple[Intent | None, list[dict]]:
        with self.lock:
            t, intent, history = self.d.get(sid, (0, None, []))
            return (intent, history) if time.time() - t < self.ttl else (None, [])

    def put(self, sid: str, intent: Intent | None, history: list[dict]) -> None:
        with self.lock:
            self.d[sid] = (time.time(), intent, history[-3:])
            self.d.move_to_end(sid)
            while len(self.d) > self.cap:
                self.d.popitem(last=False)


SESSIONS = Sessions()


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    session_id: str | None = Field(default=None, max_length=64)
    turn: int = Field(default=1, ge=1, le=10_000)


def warm() -> None:
    """Build the in-memory tables (called by the hub at startup)."""
    data.catalog()
    data.hierarchy()


@router.get("/suggestions")
def suggestions():
    limits = (f"Gemini answers up to {llm.BUDGET.per_ip} questions a day for each visitor, within a daily budget for the site. After that, rules answer. {questions.notice(True)}"
              if llm.available() else f"Rules answer every question, with no limit. {questions.notice(False)}".strip())
    return {"items": answer.STARTERS, "as_of_date": db.as_of_date().isoformat(), "llm": llm.available(), "limits": limits}


@router.get("/example")
def example():
    """One answered question for the top of the page. Saved or written by rules, so opening the page never calls the model."""
    q = answer.STARTERS[0]
    events = [ev | {"intent": None} if ev["type"] == "done" else ev for ev in saved_answers.replay(q) or answer.run(q)]
    return {"question": q, "events": [ev for ev in events if ev["type"] != "suggestions"]}


def _note(turn: questions.Turn, ev: dict) -> None:
    """What the visitor has just been shown, in words. Charts, tables and queries are left out."""
    if ev["type"] == "narrative":
        turn.show(ev["headline"], *ev.get("notes") or [], *(f"{f['title']}: {f['text']}" for f in ev.get("findings") or []), *(f"Next: {n}" for n in ev.get("next") or []))
    elif ev["type"] == "message":
        turn.show(ev["text"])
    elif ev["type"] == "done":
        turn.end("saved" if ev.get("saved") else "live" if ev.get("engine") == "gemini" else "fallback" if ev.get("fallback") else "rules", ev.get("fallback"))


@router.post("/ask")
def ask(body: Ask, request: Request):
    sid = body.session_id or ""
    if not re.fullmatch(r"[0-9a-f]{32}", sid):   # anything else is replaced
        sid = uuid.uuid4().hex
    question = masked(body.question)
    ip = llm.visitor(request.headers, request.client.host if request.client else None)

    turn = questions.Turn("Retail Analyst", question, request, sid, body.turn)

    def stream():
        try:
            last, history = SESSIONS.get(sid)
            headline = None
            for ev in saved_answers.replay(question) or agent.run(question, history, ip, last):
                if ev["type"] == "narrative":
                    headline = ev["headline"]
                if ev["type"] == "done":
                    intent = ev.get("intent")
                    if headline:
                        seen = [{k: x[k] for k in ("metric", "dimension", "filters", "start", "end")} for x in ev["analyses"]]
                        SESSIONS.put(sid, intent or last, [*history, {"question": question, "headline": headline, "looked_at": seen}])
                    ev = {**ev, "intent": intent.as_dict() if intent else None, "session_id": sid}
                yield json.dumps(ev, default=str) + "\n"
                _note(turn, ev)   # reached only once the line above has been sent
        except Exception as e:
            turn.end("error", type(e).__name__)
            log.error("ask failed: %s at %s", type(e).__name__, where(e))   # the text could hold what the visitor typed
            sorry = "Something went wrong while answering that. Try rephrasing the question."
            yield json.dumps({"type": "error", "text": sorry}) + "\n"
            turn.show(sorry)

    return questions.Stream(stream(), turn)
