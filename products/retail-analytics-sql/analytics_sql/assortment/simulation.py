"""Entry point: `generate(AssortmentConfig(...))` returns the four datasets in memory and writes nothing.

Availability, onboarding and events are always worked out over the whole horizon and then cut to the window, so the
window that is asked for can't change what happened inside it.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .availability import build_catalog, build_onboarding
from .contracts import AssortmentConfig
from .events import clip, publication_events
from .inventory import BATCH, Ranging, build_inventory, build_ranging
from .source import Sources, load_sources


@dataclass(frozen=True)
class AssortmentHistory:
    inventory: pd.DataFrame
    catalog: pd.DataFrame
    onboarding: pd.DataFrame
    publication: pd.DataFrame
    first_day: pd.Timestamp        # the window's first day
    horizon_catalog: pd.DataFrame  # diagnostic: the catalog before it was cut to the window
    outage_log: pd.DataFrame       # diagnostic: outages proposed, kept and refused, over the horizon
    ranging: Ranging               # diagnostic: the distribution pattern of each SKU, and whether sales allow it

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"inventory_daily": self.inventory, "catalog_availability": self.catalog,
                "onboarding_history": self.onboarding, "publication_events": self.publication}


def generate(cfg: AssortmentConfig | None = None, src: Sources | None = None, batch_size: int = BATCH) -> AssortmentHistory:
    """`batch_size` is the number of SKUs built at a time. It affects memory only."""
    cfg = cfg or AssortmentConfig()
    src = src or load_sources()
    first = src.as_of - pd.Timedelta(days=cfg.days - 1)
    ranging = build_ranging(src, cfg)
    catalog, log = build_catalog(src, cfg)
    events = publication_events(catalog)
    return AssortmentHistory(
        inventory=build_inventory(src, cfg, ranging, batch_size), catalog=clip(catalog, first),
        onboarding=clip(build_onboarding(src, catalog, cfg), first), publication=events[events["event_date"] >= first].reset_index(drop=True),
        first_day=first, horizon_catalog=catalog, outage_log=log, ranging=ranging)
