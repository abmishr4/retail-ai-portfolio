"""Saved answers for the starter questions, so opening the demo costs nothing.

A saved answer is replayed only while the data it was written from is unchanged.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

from retail_core import db

from .router import Intent, parse

FILE = Path(__file__).with_name("saved") / "answers.json"


# Totals of every fact table an answer can draw on. Rounded, so the same data built on another machine still matches.
TOTALS = {
    "lines": "select count(*), sum(sales), sum(cost), sum(units), count(distinct order_id), count(distinct customer_id) from fact_order_lines",
    "price_types": "select price_type, sum(sales) from fact_order_lines group by 1 order by 1",
    "traffic": "select marketing_channel, sum(visits), sum(orders), sum(demand_sales) from fact_web_traffic group by 1 order by 1",
    "shipments": "select fulfillment_type, sum(allocated_units), sum(fulfilled_units), sum(short_units) from fact_shipment_lines group by 1 order by 1",
}


def fingerprint() -> dict:
    out = {"as_of_date": db.as_of_date().isoformat(),
           "events": hashlib.sha256((db.data_dir() / "external_events.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    for name, sql in TOTALS.items():
        out[name] = [[v if isinstance(v, str) or v is None else round(float(v)) for v in row] for row in db.query(sql).values.tolist()]
    return out


def key(question: str) -> str:
    return question.strip(" ?.").lower()


def _load() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}


def replay(question: str) -> Iterator[dict] | None:
    """The saved events, or None. The data is compared on every call, so a refresh retires old answers at once."""
    saved = _load()
    events = saved.get("answers", {}).get(key(question))
    if not events or saved["fingerprint"] != fingerprint():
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
