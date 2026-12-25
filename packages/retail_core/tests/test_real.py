from concurrent.futures import ThreadPoolExecutor
from datetime import date

import duckdb
import pandas as pd
import pytest

from retail_core import real
from tools.build_online_retail import combine, net


def test_net():
    frame = pd.DataFrame({
        "order_id": ["C0", "1", "2", "3", "C4", "5", "C6"],
        "customer_id": [1, 1, 1, 2, 1, None, None],
        "item_id": ["12345"] * 7,
        "units": [-2, 6, 3, 8, -5, 4, -1],
    })
    counts = {}
    clean, unmatched = net(frame, counts)
    assert dict(zip(clean.order_id, clean.units, strict=True)) == {"1": 4, "3": 8, "5": 4}
    assert unmatched == 3
    assert counts["unmatched_or_partial_cancellations"] == 2


def test_combine():
    counts = {}
    with duckdb.connect() as con:
        con.execute("""
            create table s0 as select '1' Invoice, '84795b' StockCode, 'CARRIAGE CLOCK' Description,
                '2' Quantity, '40000' InvoiceDate, '1' Price, '1' "Customer ID", 'UK' Country;
            create table s1 as select * replace ('84795B' as StockCode) from s0;
            insert into s1 select * from s1;
            insert into s1 values
                ('C2','84795b','CARRIAGE CLOCK','-1','40001','1','1','UK'),
                ('3','23444','Next Day Carriage','1','40002','1','1','UK'),
                ('4','23574','PACKING CHARGE','1','40002','1','1','UK'),
                ('5','12345','COFFEE','1','40002','1','1','UK'),
                ('6','12346','POTTING SHED','1','40002','1','1','UK')
        """)
        frame = combine(con, counts)
    assert counts["cross_sheet_duplicates_removed"] == 1
    assert counts["item_codes_uppercased"] == counts["service_lines_removed"] == 2
    clean, unmatched = net(frame, counts)
    assert unmatched == 0
    assert clean.groupby("item_id").units.sum().to_dict() == {"84795B": 3, "12345": 1, "12346": 1}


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
               countif(item_id <> upper(item_id) or item_id in ('23444','23574')
                       or units <= 0 or unit_price <= 0 or sales <> units * unit_price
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
