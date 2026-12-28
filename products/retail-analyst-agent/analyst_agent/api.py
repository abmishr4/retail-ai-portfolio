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
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from retail_core import db, llm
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


def warm() -> None:
    """Build the in-memory tables (called by the hub at startup)."""
    data.catalog()
    data.hierarchy()


@router.get("/suggestions")
def suggestions():
    limits = (f"Gemini answers up to {llm.BUDGET.per_ip} questions a day for each visitor, within a daily budget for the site. After that, rules answer. Questions go to Google, so leave out anything private."
              if llm.available() else "Rules answer every question, with no limit.")
    return {"items": answer.STARTERS, "as_of_date": db.as_of_date().isoformat(), "llm": llm.available(), "limits": limits}


@router.get("/example")
def example():
    """One answered question for the top of the page. Saved or written by rules, so opening the page never calls the model."""
    q = answer.STARTERS[0]
    events = [ev | {"intent": None} if ev["type"] == "done" else ev for ev in saved_answers.replay(q) or answer.run(q)]
    return {"question": q, "events": [ev for ev in events if ev["type"] != "suggestions"]}


@router.post("/ask")
def ask(body: Ask, request: Request):
    sid = body.session_id or ""
    if not re.fullmatch(r"[0-9a-f]{32}", sid):   # only ids made here are used and sent back
        sid = uuid.uuid4().hex
    question = masked(body.question)
    ip = llm.visitor(request.headers, request.client.host if request.client else None)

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
        except Exception as e:
            log.error("ask failed: %s at %s", type(e).__name__, where(e))   # the text could hold what the visitor typed
            yield json.dumps({"type": "error", "text": "Something went wrong while answering that. Try rephrasing the question."}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"})
