"""HTTP interface for Ask Abhishek: the opening questions, and a streamed answer as newline-delimited JSON."""
from __future__ import annotations

import json

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from retail_core import llm, questions

from . import agent

router = APIRouter()


class Turn(BaseModel):
    question: str = Field(max_length=1500)
    answer: str = Field(max_length=1500)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=6000)   # room for a job post
    history: list[Turn] = Field(default=[], max_length=2)   # kept by the browser, not the server
    asked: list[str] = Field(default=[], max_length=40)
    conversation: str | None = Field(default=None, max_length=64)
    turn: int = Field(default=1, ge=1, le=10_000)


@router.get("/start")
def start():
    return {"items": [{"id": t["id"], "text": t["text"]} for t in agent.TOPICS.values() if t.get("start")], "live": llm.available()}


@router.post("/ask")
def ask(body: Ask, request: Request):
    ip = llm.visitor(request.headers, request.client.host if request.client else None)

    turn = questions.Turn("Ask Abhishek", body.question.strip(), request, body.conversation, body.turn)

    def stream():
        try:
            for ev in agent.run(body.question.strip(), [t.model_dump() for t in body.history], set(body.asked), ip):
                yield json.dumps({k: v for k, v in ev.items() if k not in ("reason", "cost_usd")}, ensure_ascii=False) + "\n"
                if ev["type"] == "answer":   # reached only once the line above has been sent
                    turn.show(ev["text"])
                    turn.end("live" if ev["engine"] == "gemini" else "fallback" if ev.get("reason") else "rules", ev.get("reason"))
        except Exception as e:
            turn.end("error", type(e).__name__)
            raise

    return questions.Stream(stream(), turn)
