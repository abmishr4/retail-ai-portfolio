"""HTTP interface: a streaming /ask endpoint (newline-delimited JSON) plus suggestions."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from retail_core import db, llm

from . import answer, data
from .router import Intent

router = APIRouter()
log = logging.getLogger("analyst")


class Sessions:
    """Last intent per session, in memory: capped in size and expired after 2 hours."""

    def __init__(self, cap: int = 500, ttl_s: int = 7200):
        self.cap, self.ttl, self.d, self.lock = cap, ttl_s, OrderedDict(), threading.Lock()

    def get(self, sid: str) -> Intent | None:
        with self.lock:
            t, intent = self.d.get(sid, (0, None))
            return intent if time.time() - t < self.ttl else None

    def put(self, sid: str, intent: Intent) -> None:
        with self.lock:
            self.d[sid] = (time.time(), intent)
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
    return {"items": answer.STARTERS, "as_of_date": db.as_of_date().isoformat(), "llm": llm.available()}


@router.post("/ask")
def ask(body: Ask, request: Request):
    sid = body.session_id or uuid.uuid4().hex
    ip = llm.visitor(request.headers, request.client.host if request.client else None)

    def stream():
        try:
            for ev in answer.run(body.question, SESSIONS.get(sid), ip):
                if ev["type"] == "done":
                    if ev.get("intent"):
                        SESSIONS.put(sid, ev["intent"])
                        ev["intent"] = ev["intent"].as_dict()
                    ev["session_id"] = sid
                yield json.dumps(ev, default=str) + "\n"
        except Exception:
            log.exception("ask failed")
            yield json.dumps({"type": "error", "text": "Something went wrong while answering that. Try rephrasing the question."}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"})
