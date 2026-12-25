"""DuckDB access to the synthetic retailer. Every parquet file in the data dir becomes a view."""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from pathlib import Path

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
_lock = threading.Lock()


def data_dir() -> Path:
    return Path(os.getenv("RETAIL_DATA_DIR", REPO_ROOT / "data"))


def artifacts_dir() -> Path:
    return Path(os.getenv("RETAIL_ARTIFACTS_DIR", REPO_ROOT / "artifacts"))


def ensure_data(scale: float | None = None) -> Path:
    """Generate the dataset if it is missing (first run, Docker build, CI)."""
    d = data_dir()
    if not (d / "manifest.json").exists():
        from retail_sim import SimConfig, build
        build(SimConfig(scale=scale or float(os.getenv("RETAIL_SIM_SCALE", "1.0"))), d)
    return d


def connect(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """A new in-memory connection with one view per table. Cheap: views read parquet lazily."""
    d = Path(path) if path else ensure_data()
    con = duckdb.connect()
    for f in sorted(d.glob("*.parquet")):
        con.execute(f"create view {f.stem} as select * from read_parquet('{f.as_posix()}')")
    return con


@lru_cache(maxsize=1)
def _shared() -> duckdb.DuckDBPyConnection:
    return connect()


def query(sql: str, params: list | None = None) -> pd.DataFrame:
    """Run SQL on a shared connection (thread-safe via cursor)."""
    with _lock:
        cur = _shared().cursor()
    return cur.execute(sql, params or []).df()


def scalar(sql: str, params: list | None = None):
    with _lock:
        cur = _shared().cursor()
    row = cur.execute(sql, params or []).fetchone()
    return row[0] if row else None


@lru_cache(maxsize=1)
def manifest() -> dict:
    return json.loads((ensure_data() / "manifest.json").read_text())


def as_of_date():
    """The dataset's 'today'. Never use the system clock in products."""
    return pd.Timestamp(manifest()["as_of_date"]).date()
