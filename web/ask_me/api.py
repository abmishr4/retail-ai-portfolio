"""HTTP interface for Ask Abhishek: the opening questions, and a streamed answer as newline-delimited JSON."""
from __future__ import annotations

import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from retail_core import llm

from . import agent

router = APIRouter()


class Turn(BaseModel):
    question: str = Field(max_length=1500)
    answer: str = Field(max_length=1500)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=6000)   # room for a job post
    history: list[Turn] = Field(default=[], max_length=2)   # kept by the browser, so the server stores nothing
    asked: list[str] = Field(default=[], max_length=40)


@router.get("/start")
def start():
    return {"items": [{"id": t["id"], "text": t["text"]} for t in agent.TOPICS.values() if t.get("start")], "live": llm.available()}


@router.post("/ask")
def ask(body: Ask, request: Request):
    ip = llm.visitor(request.headers, request.client.host if request.client else None)

    def stream():
        for ev in agent.run(body.question.strip(), [t.model_dump() for t in body.history], set(body.asked), ip):
            yield json.dumps({k: v for k, v in ev.items() if k not in ("reason", "cost_usd")}, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"})
