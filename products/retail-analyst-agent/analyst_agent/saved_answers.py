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


# One exact number per fact table an answer can draw on. Each amount is weighted by its day, product and place, so
# moving sales between weeks changes it too. Whole cents keep it identical on another machine.
_DAY = "date_diff('day', date '2020-01-01', {})"
_ROW = "sum(md5_number_lower(concat_ws('|', {}))::hugeint)::varchar"
TOTALS = {
    # What a sale is filed under, so moving a product to another class changes it as well.
    "products": f"""select count(*), {_ROW.format("sku_id, style_id, style_name, brand, tier, class_name, department_name, division_name, list_price, launch_date")}
                    from dim_product""",
    "stores": f"select count(*), {_ROW.format('store_id, store_name, dma, state, region, open_date, close_date')} from dim_store",
    "calendar": f"select count(*), {_ROW.format('date, fiscal_year, fiscal_quarter, fiscal_month, fiscal_week, week_start, week_end')} from dim_calendar",
    "lines": f"""select channel, price_type, fulfillment_type, count(*), sum(units),
                        sum(round(sales * 100)::hugeint * {_DAY.format("order_date")} * (sku_id % 9973 + 1) * (coalesce(store_id, 0) + 1))::varchar,
                        sum(round(cost * 100)::hugeint * {_DAY.format("order_date")})::varchar,
                        sum((coalesce(customer_id, 0) + 1)::hugeint * {_DAY.format("order_date")})::varchar
                 from fact_order_lines group by 1, 2, 3 order by 1, 2, 3""",
    "traffic": f"""select marketing_channel, sum(visits * {_DAY.format("date")})::varchar, sum(orders * {_DAY.format("date")})::varchar,
                          sum(round(demand_sales * 100)::hugeint * {_DAY.format("date")})::varchar
                   from fact_web_traffic group by 1 order by 1""",
    "shipments": """select fulfillment_type, sum(allocated_units::hugeint * line_id)::varchar, sum(fulfilled_units::hugeint * line_id)::varchar,
                           sum(short_units::hugeint * line_id * (ship_node + 1))::varchar
                    from fact_shipment_lines group by 1 order by 1""",
}


def fingerprint() -> str:
    seen = [db.as_of_date().isoformat(), (db.data_dir() / "external_events.json").read_text(encoding="utf-8")]
    seen += [db.query(sql).astype(str).to_csv(index=False, lineterminator="\n") for sql in TOTALS.values()]
    return hashlib.sha256("\n".join(seen).encode()).hexdigest()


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
