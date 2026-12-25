"""What the agent may talk about. The loop, the tools and the prompt read this object, so a second
dataset can be added by building another one."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from retail_core import db

from .analysis import DATA_START
from .data import catalog
from .semantic import DIMENSIONS, METRICS, Metric


@dataclass(frozen=True)
class Dataset:
    name: str
    first_day: date
    as_of: date
    metrics: dict[str, Metric]
    dimensions: list[str]
    catalog: dict[str, list[str]]   # dimension -> every value a filter may take
    currency: str
    tools: tuple[str, ...]          # names in tools.TOOLS this dataset supports


@lru_cache(maxsize=1)
def retailer() -> Dataset:
    return Dataset(
        name="a fictional general-merchandise retailer with synthetic data", first_day=DATA_START, as_of=db.as_of_date(),
        metrics=METRICS, dimensions=list(DIMENSIONS), catalog=catalog(), currency="US dollars",
        tools=("get_totals", "break_down", "get_trend", "explain_change", "site_traffic", "fulfillment", "customers", "events"))
