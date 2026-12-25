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
        g = result[key]
        assert g["slipped"] == expected
        assert g["due_value"] == pytest.approx(g["on_time"] + expected, abs=0.01)
        assert 0 < g["watched"] < g["still_missing"] < g["followed"] < g["slipped"]
        assert g["slipped"] == pytest.approx(g["too_recent"] + g["late"] + g["faded"] + g["still_missing"], abs=0.05)
        assert g["slipped_share_of_sales"] == round(expected / g["total_sales"], 6)


def test_every_figure_describes_the_same_slipped_repeats(monkeypatch):
    with duckdb.connect() as con:
        # Three purchases eight days apart: judged ten days after the last one, and again after sixteen.
        # The data ends on day 122, so 90 more days fit only when the second date is day 32 or earlier.
        con.execute("""
            create table lines as
            select id customer_id, 'A' item_id, date '2011-01-01' + d + delay order_date, false wholesale, id sales
            from (values (1,0),(2,0),(3,1),(4,0),(5,0),(6,92)) c(id,delay) cross join (values (0),(8),(16)) days(d)
            union all
            select null, 'A', date '2010-12-01' + d::int, false, 100 from range(154) t(d)   -- the item keeps selling
            union all
            select id, item, date '2011-01-01' + d, false, 0
            from (values (1,'B',32),(2,'B',33),(4,'A',30),(5,'A',26),(null,'B',122)) visits(id,item,d)
        """)
        monkeypatch.setattr(real, "query", lambda sql, params=None: con.execute(sql, params).df())
        monkeypatch.setattr(real, "available", lambda: True)
        g = opportunity.size(CFG)["retail"]
    assert g["on_time"] == 5                      # 5 rebought by the cut-off
    extra = 4 * 3 / 4 + 5 * 3 / 4             # 4 and 5 then missed the repeat after that one
    assert g["slipped"] == 1 + 2 + 3 + 4 + 6 + extra      # 4 was only late
    assert g["followed"] == 1 + 2 + 3 + 4 + extra         # 6 slipped too close to the end to know
    assert g["still_missing"] == 1 + 2 + 3 + extra
    assert g["watched"] == 1 + 2 and g["watched_customers"] == 2
    assert g["returned_customer_share"] == 0.5                  # 1 shopped on the judging day, 2 the day after
    assert g["returned_value_share"] == round(2 / 3, 6)         # by value the answer is different


def test_recount():
    end = real.date_range()[1]
    events = opportunity._events(end, CFG)
    assert not events.duplicated(["customer_id", "item_id", "d"]).any()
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
                    full = dates[i] + timedelta(days=int(cycle * 2 + 0.5))
                    missing = not (i + 1 < len(dates) and dates[i + 1] <= full)
                    expected[customer, item, dates[i]] = (values[i], timely, missing, last > full)
    subset = events[events.customer_id.isin(sample)]
    assert set(subset.customer_id) == set(sample)
    assert len(subset) == len(expected)
    for row in subset.itertuples():
        value, timely, missing, returned = expected[row.customer_id, row.item_id, row.d]
        assert row.usual_sales == pytest.approx(value)
        assert (row.on_time, row.still_missing, row.returned) == (timely, missing, returned)


def test_page_endpoint_serves_the_published_real_sizing(monkeypatch, tmp_path):
    import json

    from next_purchase import api

    monkeypatch.setattr(api, "out_dir", lambda: tmp_path)
    for value in (None, {"currency": "GBP"}):   # None is what the pipeline writes when the dataset is absent
        (tmp_path / "real.json").write_text(json.dumps(value), encoding="utf-8")
        assert api.real() == value
