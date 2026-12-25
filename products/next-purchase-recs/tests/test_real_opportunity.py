from datetime import timedelta

import pandas as pd
import pytest

from next_purchase import real_opportunity as opportunity
from retail_core import real

CFG = {"grace_cycles": 0.25, "max_cycle_days": 180}


def test_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(real, "_FILE", tmp_path / "missing.parquet")
    assert not real.available()
    assert opportunity.size(CFG) is None


def test_repeat_values():
    result = opportunity.size(CFG)
    for key, expected in [("retail", 1052265), ("wholesale", 373318.90)]:
        group = result[key]
        assert group["slipped"] == group["robustness"]["0.25"] == expected
        assert group["due_value"] == pytest.approx(group["on_time"] + expected, abs=0.01)
        assert 0 < group["slipped_with_later_purchase"] < expected
        assert group["slipped_after_full_extra_cycle"] < group["robustness"]["0.5"] < expected
        assert group["share_of_sales"] == round(expected / group["total_sales"], 6)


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
                    expected[customer, item, dates[i]] = (values[i], timely, last > dates[i])
    subset = events[events.customer_id.isin(sample) & (events.grace == 0.25)]
    assert set(subset.customer_id) == set(sample)
    assert len(subset) == len(expected)
    for row in subset.itertuples():
        value, timely, returned = expected[row.customer_id, row.item_id, row.d]
        assert row.usual_sales == pytest.approx(value)
        assert (row.on_time, row.returned) == (timely, returned)
