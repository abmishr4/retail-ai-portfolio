from datetime import timedelta

import duckdb
import pandas as pd
import pytest

from next_purchase import real_opportunity as opportunity
from retail_core import real

CFG = {"grace_cycles": 0.25, "max_cycle_days": 180}


def test_missing(monkeypatch):
    monkeypatch.setattr(real, "_FILE", real._FILE.with_name("missing.parquet"))
    assert not real.available()
    assert opportunity.size(CFG) is None


def test_repeat_values():
    result = opportunity.size(CFG)
    assert result["guest_sales"] == 1386506.04
    for key, expected in [("retail", 1052205), ("wholesale", 373318.90)]:
        group = result[key]
        assert group["slipped"] == group["robustness"]["0.25"] == expected
        assert group["due_value"] == pytest.approx(group["on_time"] + expected, abs=0.01)
        assert 0 < group["slipped_customer_came_back"] + group["slipped_customer_gone"] < expected
        assert group["slipped_after_full_extra_cycle"] < group["robustness"]["0.5"] < expected
        assert group["share_of_sales"] == round(expected / group["total_sales"], 6)


def test_follow_up(monkeypatch):
    with duckdb.connect() as con:
        # Three purchases eight days apart give a judgment on day 26 or 27.
        con.execute("""
            create table lines as
            select id customer_id, 'A' item_id, date '2011-01-01' + offset_days + delay order_date,
                   false wholesale, id sales
            from (values (1,0),(2,0),(3,1)) customers(id,delay)
            cross join (values (0),(8),(16)) days(offset_days)
            union all
            select id, 'B', date '2011-01-01' + d, false, 1
            from (values (1,25),(1,26),(2,27),(3,28),(null,116)) visits(id,d)
        """)
        monkeypatch.setattr(real, "query", lambda sql, params=None: con.execute(sql, params).df())
        monkeypatch.setattr(real, "available", lambda: True)
        result = opportunity.size(CFG)
    group = result["retail"]
    assert result["guest_sales"] == 1
    assert group["share_of_sales"] == round(6 / 22, 6)
    assert group["eligible_slipped_events"] == 2
    assert group["eligible_slipped_share"] == round(2 / 3, 6)
    assert group["slipped_customer_came_back"] == 2
    assert group["slipped_customer_gone"] == 1
    assert group["slipped_customer_came_back_share"] == round(2 / 3, 6)


def test_recount():
    end = real.date_range()[1]
    events = opportunity._events(end, CFG)
    assert not events.duplicated(["customer_id", "item_id", "d", "grace"]).any()
    sample = [12471, 12681, 14298, 15769]
    lines = real.query("select * from lines where customer_id in (select unnest(?))", [sample])
    expected = {}
    for customer, orders in lines.groupby("customer_id"):
        last = orders.order_date.max()
        daily = orders.groupby(["item_id", "order_date"]).sales.sum().reset_index()
        for item, history in daily.groupby("item_id"):
            dates = history.order_date.tolist()
            if len(dates) < 3:
                continue
            gaps = history.order_date.diff().dt.days.expanding().median().tolist()
            values = history.sales.expanding().mean().tolist()
            for i in range(2, len(dates)):
                cycle = max(7, gaps[i])
                judged = dates[i] + timedelta(days=int(cycle * 1.25 + 0.5))
                if cycle <= 180 and 0 <= (pd.Timestamp(end) - judged).days < 364:
                    timely = i + 1 < len(dates) and dates[i + 1] <= judged
                    expected[customer, item, dates[i]] = (values[i], timely, last > judged)
    subset = events[events.customer_id.isin(sample) & (events.grace == 0.25)]
    assert set(subset.customer_id) == set(sample)
    assert len(subset) == len(expected)
    for row in subset.itertuples():
        value, timely, returned = expected[row.customer_id, row.item_id, row.d]
        assert row.usual_sales == pytest.approx(value)
        assert (row.on_time, row.returned) == (timely, returned)


def test_page_endpoint_serves_the_published_real_sizing(monkeypatch, tmp_path):
    import json

    from next_purchase import api

    monkeypatch.setattr(api, "out_dir", lambda: tmp_path)
    for value in (None, {"currency": "GBP"}):   # None is what the pipeline writes when the dataset is absent
        (tmp_path / "real.json").write_text(json.dumps(value), encoding="utf-8")
        assert api.real() == value
