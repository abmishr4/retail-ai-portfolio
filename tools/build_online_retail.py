"""Offline rebuild of UCI Online Retail II. Pass --source for a local archive."""

import argparse
import json
import tempfile
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import duckdb
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
OUT = Path(__file__).resolve().parents[1] / "packages/retail_core/retail_core/real_data"
SERVICES = {"23444": "Next Day Carriage", "23574": "PACKING CHARGE"}


def read(con, archive, tmp, counts):
    con.execute("install excel; load excel")
    path = ZipFile(archive).extract("online_retail_II.xlsx", tmp)
    for i, year in enumerate((2009, 2010)):
        sheet = f"Year {year}-{year + 1}"
        con.execute(
            f"""create table s{i} as select * from read_xlsx(
            ?, sheet='{sheet}', all_varchar=true, stop_at_empty=false)""",
            [path],
        )
        counts[sheet] = con.execute(f"select count(*) from s{i}").fetchone()[0]
    return combine(con, counts)


def combine(con, counts):
    total = 0
    counts["item_codes_uppercased"] = 0
    for sheet in ("s0", "s1"):
        rows, changed = con.execute(
            f"select count(*), countif(StockCode <> upper(StockCode)) from {sheet}"
        ).fetchone()
        total += rows
        counts["item_codes_uppercased"] += changed
        con.execute(f"update {sheet} set StockCode = upper(StockCode) where StockCode <> upper(StockCode)")
    frame = con.execute("""
        select Invoice order_id, StockCode item_id, Description item,
               try_cast(Quantity as double) units,
               timestamp '1899-12-30' + to_seconds(round(InvoiceDate::double * 86400))
                   purchased,
               Price::double unit_price, "Customer ID"::bigint customer_id, Country country
        from (from s0 union all (from s1 except all from s0))
        order by purchased, Invoice like 'C%' desc, Invoice, StockCode, Price, Description
    """).df()
    counts["cross_sheet_duplicates_removed"] = total - len(frame)
    counts["deduplicated"] = len(frame)
    frame = frame[frame.item_id.str.fullmatch(r"[0-9]{5}[A-Z]*", na=False)]
    counts["product_codes"] = len(frame)
    service = frame.item_id.isin(SERVICES)
    counts["service_lines_removed"] = int(service.sum())
    return frame[~service]


def net(frame, counts):
    # At equal timestamps process cancellations first. Guests have no match key.
    stack = {}
    units = frame.units.to_numpy(dtype="int64", copy=True)
    unmatched = remaining = 0
    for i, (customer, code, invoice) in enumerate(
        frame[["customer_id", "item_id", "order_id"]].itertuples(index=False, name=None)
    ):
        if pd.isna(customer):
            prior = []
        else:
            prior = stack.setdefault((customer, code), [])
        if not invoice.startswith("C"):
            prior.append(i)
            continue
        left = -units[i]
        while left and prior:
            j = prior[-1]
            take = min(left, units[j])
            units[j] -= take
            left -= take
            if not units[j]:
                prior.pop()
        if left:
            unmatched += 1
            remaining += int(left)
    counts["unmatched_or_partial_cancellations"] = unmatched
    return frame.assign(units=units).loc[units > 0], remaining


def build(archive, tmp):
    counts = {}
    with duckdb.connect() as con:
        df = read(con, archive, tmp, counts)
        df = df[df.unit_price > 0]
        counts["positive_price"] = len(df)
        cancel = df.order_id.str.startswith("C")
        df = df[(df.units % 1 == 0) & ((cancel & (df.units < 0)) | (~cancel & (df.units > 0)))]
        counts["valid_quantity"] = len(df)
        buys = df[df.units > 0]
        counts["purchases"] = len(buys)
        counts["cancellations"] = len(df) - len(buys)
        clean, unmatched = net(df, counts)
        counts["net_lines"] = len(clean)
        con.register("purchases", clean)
        con.execute(r"""
            create table lines as
            with names as (
                select item_id, mode(trim(regexp_replace(item, '\s+', ' ', 'g')) order by item) item
                from purchases where trim(item) <> '' group by item_id
            ), orders as (
                select customer_id, order_id, sum(units) qty from purchases
                where customer_id is not null group by all
            ), customers as (
                select customer_id, median(qty) >= 500 wholesale from orders group by customer_id
            )
            select order_id, purchased::date order_date, customer_id, item_id,
                   coalesce(n.item, item_id) as item, units, unit_price, units * unit_price sales,
                   country, coalesce(wholesale, false) wholesale
            from purchases p left join names n using(item_id) left join customers using(customer_id)
            order by item_id, order_id, unit_price, units
        """)
        OUT.mkdir(exist_ok=True)
        con.execute("copy lines to ? (format parquet, compression zstd)", [str(OUT / "online_retail_ii.parquet")])
        units, sales, orders = con.execute(
            "select sum(units), round(sum(sales), 3), count(distinct order_id) from lines"
        ).fetchone()
    gross = round(float((buys.units * buys.unit_price).sum()), 3)
    info = {
        "title": "Online Retail II",
        "authors": ["Daqing Chen"],
        "url": "https://doi.org/10.24432/C5CG6D",
        "download": URL,
        "licence": "CC BY 4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "changes": [
            "Uppercase stock codes on both raw sheets before comparing rows.",
            "Subtract exact overlap with multiplicity. Keep five-digit codes with optional letters.",
            "Remove service codes " + ", ".join(f"{k} ({v})" for k, v in SERVICES.items()) + ".",
            "Require positive price and signed integer quantities (negative only for C invoices).",
            "Reverse latest strictly earlier purchases by customer and stock code at purchase price. Ignore unmatched units.",
            "Use most frequent whitespace-normalized name per code. Convert timestamps to calendar dates.",
            "Wholesale proxy: median net units per order across all dates >= 500. Guests are retail.",
        ],
        "rows": counts,
        "currency": "GBP",
        "orders": orders,
        "gross_units": int(buys.units.sum()),
        "cancelled_units": int(-df[df.units < 0].units.sum()),
        "unmatched_units": unmatched,
        "matched_units": int(buys.units.sum()) - units,
        "units": units,
        "gross_sales": gross,
        "reversed_sales": round(gross - sales, 3),
        "sales": sales,
    }
    (OUT / "SOURCE.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        archive = args.source or Path(tmp) / "source.zip"
        if not args.source:
            urlretrieve(URL, archive)
        build(archive, tmp)
