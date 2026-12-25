"""Isolated reads of the bundled UCI extract."""

import json
from datetime import date
from pathlib import Path

import duckdb
from pandas import DataFrame

_FILE = Path(__file__).with_name("real_data") / "online_retail_ii.parquet"


def available() -> bool:
    return _FILE.is_file()


def source() -> dict:
    return json.loads(_FILE.with_name("SOURCE.json").read_text(encoding="utf8"))


def query(sql, params=None) -> DataFrame:
    with duckdb.connect() as con:
        con.read_parquet(str(_FILE)).create_view("lines")
        con.execute("set allowed_paths = [?]", [str(_FILE)])
        con.execute("set enable_external_access=false")
        con.execute("set lock_configuration=true")
        statements = con.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Expected a single read-only query")
        return con.execute(sql, params).df()


def date_range() -> tuple[date, date]:
    row = query("select min(order_date), max(order_date) from lines").iloc[0]
    return row.iloc[0].date(), row.iloc[1].date()
