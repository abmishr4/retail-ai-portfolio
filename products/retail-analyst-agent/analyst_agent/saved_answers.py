"""Saved answers for the starter questions, so opening the demo costs nothing.

A saved answer is replayed only while the data it was written from is unchanged.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from retail_core import db

from .router import Intent, parse

FILE = Path(__file__).with_name("saved") / "answers.json"


def fingerprint() -> dict:
    return {"as_of_date": db.as_of_date().isoformat(), "sales": round(float(db.scalar("select sum(sales) from fact_order_lines")), 2)}


def key(question: str) -> str:
    return question.strip(" ?.").lower()


@lru_cache(maxsize=1)
def _load() -> dict[str, list[dict]]:
    if not FILE.exists():
        return {}
    saved = json.loads(FILE.read_text(encoding="utf-8"))
    return saved["answers"] if saved["fingerprint"] == fingerprint() else {}


def replay(question: str) -> Iterator[dict] | None:
    events = _load().get(key(question))
    if not events:
        return None

    def play():
        for ev in events:
            if ev["type"] == "done":
                ev = {**ev, "intent": _intent(question), "cost_usd": 0.0, "saved": True}
            yield ev
    return play()


def _intent(question: str) -> Intent | None:
    i = parse(question)
    return i if i.period else None
