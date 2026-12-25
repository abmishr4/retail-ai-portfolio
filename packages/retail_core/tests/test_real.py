from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from retail_core import real


def test_reconcile():
    info = real.source()
    rows = info["rows"]
    assert real._FILE.stat().st_size < 15_000_000
    assert real.date_range() == (date(2009, 12, 1), date(2011, 12, 9))
    assert rows["deduplicated"] + rows["cross_sheet_duplicates_removed"] == 525461 + 541910
    assert rows["cross_sheet_duplicates_removed"] == 22523
    assert rows["valid_quantity"] == rows["purchases"] + rows["cancellations"]
    assert info["matched_units"] + info["unmatched_units"] == info["cancelled_units"]
    r = real.query("""
        select count(*) n, sum(units) units, sum(sales) sales, count(distinct order_id) orders,
               count(distinct item_id) codes, count(distinct (item_id,item)) names,
               countif(units <= 0 or unit_price <= 0 or sales <> units * unit_price
                       or starts_with(order_id,'C') or (customer_id is null and wholesale)) bad
        from lines
    """).iloc[0]
    assert r.n == rows["net_lines"]
    assert r.orders == info["orders"] and r.codes == r.names and r.bad == 0
    assert r.units == info["units"] == info["gross_units"] - info["matched_units"]
    assert round(r.sales, 2) == info["sales"] == round(info["gross_sales"] - info["reversed_sales"], 2)


def test_isolated_reads():
    with pytest.raises(ValueError):
        real.query("select 1; delete from lines")
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda i: real.query("select ? from lines limit 1", [i]).iat[0, 0], range(4)))
    assert results == list(range(4))
