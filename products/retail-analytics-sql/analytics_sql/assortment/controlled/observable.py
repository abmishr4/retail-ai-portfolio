"""Entry point for anything production-facing: `simulate(cfg)` returns what a retailer's own systems would have recorded.

Hidden demand, reasons and pattern labels never pass through here. They are only available from `evaluation`, which
this module doesn't import.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..events import clip, number_episodes, publication_events
from .config import CONTRACTS, NAMESPACE, PRICE_TYPES, RESTRICTIONS, STAGES, ControlledConfig
from .engine import Batch, Recorder, run_batch
from .plan import FAR, Plan, build_plan
from .world import World, load_world


@dataclass(frozen=True)
class Observable:
    simulation: str
    first_day: pd.Timestamp
    inventory_daily: pd.DataFrame
    store_transactions: pd.DataFrame
    online_transactions: pd.DataFrame
    store_assortment: pd.DataFrame
    catalog_availability: pd.DataFrame
    onboarding_history: pd.DataFrame
    publication_events: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        """Names carry the namespace, so they can't be registered over a table of the frozen retailer."""
        return {f"{NAMESPACE}_{name}": getattr(self, name) for name in CONTRACTS}


def simulate(cfg: ControlledConfig | None = None, world: World | None = None, class_ids=None, batch_classes: int = 12) -> Observable:
    """`class_ids` limits the run to some classes, with the same results for them. `batch_classes` affects speed and memory only."""
    cfg, world = cfg or ControlledConfig(), world or load_world()
    plan = build_plan(world, cfg)
    return assemble(cfg, world, plan, execute(cfg, world, plan, class_ids, batch_classes))


def execute(cfg: ControlledConfig, world: World, plan: Plan, class_ids=None, batch_classes: int = 12, record: bool = False) -> list[Batch]:
    if batch_classes < 1:
        raise ValueError("batch_classes must be at least 1")
    cls = world.products["class_id"].to_numpy()
    ids = np.unique(cls) if class_ids is None else np.unique(np.asarray(class_ids))
    groups = [np.flatnonzero(np.isin(cls, ids[i:i + batch_classes])) for i in range(0, len(ids), batch_classes)]
    return [run_batch(world, plan, cfg, rows, Recorder() if record else None) for rows in groups]


def day(world: World, off) -> np.ndarray:
    return world.as_of.to_datetime64().astype("datetime64[ns]") + np.asarray(off).astype("timedelta64[D]")


def price(world: World, plan: Plan, cfg: ControlledConfig, rows, off, kind=None) -> tuple[np.ndarray, np.ndarray]:
    """Unit price and price type of SKUs on days. Stores and the site charge the same, except where a store is selling off."""
    promo = plan.discount[plan.class_row[rows], np.asarray(off) - plan.start]
    if kind is None:
        kind = np.where(off >= plan.clear_from[rows], 2, np.where(promo > 0, 1, 0))
    cut = np.select([kind == 2, kind == 1], [cfg.clearance_discount, promo], 0.)
    return np.round(world.products["list_price"].to_numpy()[rows] * (1 - cut), 2), kind


def intervals(code: np.ndarray, start: int) -> pd.DataFrame:
    """Runs of equal values in a SKU x day array. A negative code means no row."""
    n, days = code.shape
    new = np.ones((n, days), bool)
    new[:, 1:] = code[:, 1:] != code[:, :-1]
    i, a = np.nonzero(new)
    b = np.r_[a[1:], 0]
    b[np.r_[i[1:] != i[:-1], True]] = days
    out = pd.DataFrame({"row": i, "from": a + start, "to": b + start, "code": code[i, a], "left_censored": a == 0, "open": b == days})
    return out[out["code"] >= 0].reset_index(drop=True)


def _dated(world, x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"sku_id": world.products["sku_id"].to_numpy()[x["row"]], "effective_from": day(world, x["from"]),
                         "effective_to": pd.Series(day(world, x["to"])).where(~x["open"].to_numpy()), "interval_from": day(world, x["from"]),
                         "left_censored": x["left_censored"].to_numpy()})


def _names(codes: np.ndarray, names) -> pd.Series:
    return pd.Series(np.array([None, *names], object)[codes + 1]).astype("str").where(codes >= 0)


def catalog_tables(world: World, plan: Plan, keep: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Catalog, onboarding and events over the whole simulated period, from the plan's daily states."""
    axis = np.arange(plan.start, 1)
    exists = ((plan.stage >= 0) | (axis >= plan.launch[:, None])) & keep[:, None]
    buy = plan.online & ~plan.hold
    code = plan.active + 2 * plan.online + 4 * buy + 8 * (plan.restriction.astype(np.int16) + 1)
    x = intervals(np.where(exists, code, -1), plan.start)
    c = x["code"].to_numpy()
    catalog = _dated(world, x).assign(is_active=c % 2 == 1, is_online=c // 2 % 2 == 1, is_purchasable=c // 4 % 2 == 1,
                                      restriction_category=_names(c // 8 - 1, RESTRICTIONS))
    catalog = catalog.sort_values(["sku_id", "effective_from"], ignore_index=True)
    catalog["offline_episode"] = number_episodes(catalog)
    launched = catalog[catalog["effective_from"] >= catalog["sku_id"].map(pd.Series(day(world, np.maximum(plan.launch, -FAR)), world.products["sku_id"]))]
    events = publication_events(launched.assign(state_provenance="", restriction_provenance=None, observed_today=False).reset_index(drop=True))
    x = intervals(np.where(keep[:, None], plan.stage, -1), plan.start)
    stages = _dated(world, x).assign(stage=_names(x["code"].to_numpy(), STAGES)).sort_values(["sku_id", "effective_from"], ignore_index=True)
    return catalog, stages, events


def _inventory(cfg, world, plan, batches) -> pd.DataFrame:
    """One row per SKU and day on sale, filled column by column so that nothing is held twice."""
    sku = world.products["sku_id"].to_numpy()
    first = 1 - cfg.days
    a, b = np.maximum(plan.launch, first), np.minimum(plan.gone, 1)
    length, order = np.zeros(len(sku), np.int64), np.argsort(sku)
    rows = np.concatenate([x.rows for x in batches])
    length[rows] = np.maximum(b[rows] - a[rows], 0)
    at = np.zeros(len(sku), np.int64)
    at[order] = np.cumsum(length[order]) - length[order]
    size = length.sum()
    axis = np.arange(first, 1)
    spots = []
    for x in batches:
        keep = (axis >= a[x.rows, None]) & (axis < b[x.rows, None])
        n = length[x.rows]
        spots.append((keep, np.repeat(at[x.rows], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)))
    out = {"business_date": np.empty(size, "datetime64[ns]"), "sku_id": np.empty(size, np.int64)}
    dates = day(world, axis)
    for x, (keep, spot) in zip(batches, spots, strict=True):
        i, j = np.nonzero(keep)
        out["business_date"][spot], out["sku_id"][spot] = dates[j], sku[x.rows[i]]
    for c in list(batches[0].inventory):
        v = np.empty(size, batches[0].inventory[c].dtype)
        for x, (keep, spot) in zip(batches, spots, strict=True):
            v[spot] = x.inventory.pop(c)[keep]
        out[c] = v
    return pd.DataFrame(out, copy=False)


def _sales(cfg, world, plan, parts: list[np.ndarray], place: str) -> pd.DataFrame:
    off, rows, where, units, kind = np.concatenate(parts, axis=1)
    sku = world.products["sku_id"].to_numpy()[rows]
    if place == "store_id":
        where = world.stores["store_id"].to_numpy()[where]
    order = np.lexsort((where, sku, off))
    off, rows, sku, where, units, kind = (x[order] for x in (off, rows, sku, where, units, kind))
    each = price(world, plan, cfg, rows, off, kind)[0]
    return pd.DataFrame({"business_date": day(world, off), "sku_id": sku, place: where.astype(np.int64), "price_type": pd.Categorical.from_codes(kind.astype(np.int8), PRICE_TYPES),
                         "units": units.astype(np.int32), "unit_price": each, "sales": np.round(each * units, 2)}, copy=False)


def assemble(cfg: ControlledConfig, world: World, plan: Plan, batches: list[Batch]) -> Observable:
    first = world.as_of - pd.Timedelta(days=cfg.days - 1)
    keep = np.zeros(len(world.products), bool)
    keep[np.concatenate([x.rows for x in batches])] = True
    catalog, stages, events = catalog_tables(world, plan, keep)

    row, store, off, sign = np.concatenate([x.assortment for x in batches], axis=1)
    order = np.lexsort((off, store, row))
    row, store, off, sign = row[order], store[order], off[order], sign[order]
    a = np.flatnonzero(sign == 1)
    ends = np.r_[sign[1:], 1][a] == -1                # a start is followed by its own end, unless it is still running
    assortment = pd.DataFrame({
        "sku_id": world.products["sku_id"].to_numpy()[row[a]], "store_id": world.stores["store_id"].to_numpy()[store[a]], "effective_from": day(world, off[a]),
        "effective_to": pd.Series(day(world, np.r_[off[1:], 0][a])).where(ends), "left_censored": off[a] == plan.start})
    assortment = clip(assortment.sort_values(["sku_id", "store_id", "effective_from"], ignore_index=True), first)

    sales = _sales(cfg, world, plan, [x.store_sales for x in batches], "store_id")
    web = _sales(cfg, world, plan, [x.online_sales for x in batches], "ship_node")
    tables = {"inventory_daily": _inventory(cfg, world, plan, batches), "store_transactions": sales, "online_transactions": web, "store_assortment": assortment,
              "catalog_availability": clip(catalog, first), "onboarding_history": clip(stages, first),
              "publication_events": events[events["event_date"] >= first].reset_index(drop=True)}
    for name, df in tables.items():
        df["simulation"] = pd.Categorical.from_codes(np.zeros(len(df), np.int8), [cfg.simulation_id])
        tables[name] = df[list(CONTRACTS[name].columns)]
    return Observable(cfg.simulation_id, first, **tables)
