"""EVALUATION ONLY. The hidden side of the simulation: who wanted what, and what became of them.

Nothing that serves a report may import this module. It uses the same engine as `observable.simulate`, with a recorder
attached, so asking for the truth can't change what is observed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import CAUSES, OUTCOMES, PATTERNS, RESPONSES, ControlledConfig
from .observable import Observable, assemble, day, execute, intervals, price
from .plan import GAP_CAUSES, Plan, build_plan
from .world import World, load_world


@dataclass(frozen=True)
class EvaluationTruth:
    """Covers the whole simulated period, warm-up included, because a request can be settled later than it was made."""
    simulation: str
    online_demand: pd.DataFrame    # day x SKU: units wanted online, completed at once, and prevented by cause
    store_demand: pd.DataFrame     # day x SKU: units wanted in stores that offered the SKU, and sold
    requests: pd.DataFrame         # one row per prevented online unit, with its single outcome
    products: pd.DataFrame         # hidden rates and distribution pattern of each SKU
    gaps: pd.DataFrame             # planned gaps, by style, with the reason
    gap_days: pd.DataFrame         # intervals of each SKU's unavailability, with the reason


def simulate_with_truth(cfg: ControlledConfig | None = None, world: World | None = None, class_ids=None, batch_classes: int = 12) -> tuple[Observable, EvaluationTruth]:
    cfg, world = cfg or ControlledConfig(), world or load_world()
    return run(cfg, world, build_plan(world, cfg), class_ids, batch_classes)


def run(cfg: ControlledConfig, world: World, plan: Plan, class_ids=None, batch_classes: int = 12) -> tuple[Observable, EvaluationTruth]:
    batches = execute(cfg, world, plan, class_ids, batch_classes, record=True)
    truth = _truth(cfg, world, plan, batches)
    return assemble(cfg, world, plan, batches), truth


def _truth(cfg, world, plan, batches) -> EvaluationTruth:
    sku = world.products["sku_id"].to_numpy()

    def join(parts):
        return np.concatenate(parts, axis=1)
    off, row, want, done, *blocked = join([y for x in batches for y in x.recorder.online])
    online = pd.DataFrame({"business_date": day(world, off), "sku_id": sku[row], "intended_units": want, "completed_units": done,
                           **{f"prevented_{c}_units": v for c, v in zip(CAUSES, blocked, strict=True)}, "unit_price": price(world, plan, cfg, row, off)[0]})
    off, row, want, sold = join([y for x in batches for y in x.recorder.store])
    store = pd.DataFrame({"business_date": day(world, off), "sku_id": sku[row], "intended_units": want, "completed_units": sold})
    truth = [_requests(cfg, world, plan, x.recorder) for x in batches]
    rows = np.sort(np.concatenate([x.rows for x in batches]))
    products = pd.DataFrame({"sku_id": sku[rows], "style_id": world.products["style_id"].to_numpy()[rows], "class_id": world.products["class_id"].to_numpy()[rows],
                             "pattern": np.array(PATTERNS)[plan.pattern[rows]], "store_rate": plan.store_rate[rows], "online_rate": plan.online_rate[rows],
                             "drop_ship": world.products["drop_ship"].to_numpy()[rows]})
    keep = np.isin(np.arange(len(sku)), rows)
    x = intervals(np.where((plan.cause > 0) & keep[:, None], plan.cause, -1), plan.start)
    gap_days = pd.DataFrame({"sku_id": sku[x["row"]], "scenario": np.array(GAP_CAUSES)[x["code"]], "effective_from": day(world, x["from"]),
                             "effective_to": pd.Series(day(world, x["to"])).where(~x["open"]), "left_censored": x["left_censored"]})
    gaps = plan.gaps[plan.gaps["style_id"].isin(products["style_id"])].reset_index(drop=True)

    def tidy(df, by):
        return df.sort_values(by, ignore_index=True)
    return EvaluationTruth(cfg.simulation_id, tidy(online, ["business_date", "sku_id"]), tidy(store, ["business_date", "sku_id"]),
                           tidy(pd.concat(truth, ignore_index=True), ["request_date", "sku_id", "unit"]), products, gaps, gap_days)


def _requests(cfg, world, plan, recorder) -> pd.DataFrame:
    sku, store = world.products["sku_id"].to_numpy(), world.stores["store_id"].to_numpy()
    if not recorder.events:
        recorder.events.append(np.zeros((11, 0), np.int64))
    ids, off, row, unit, cause, stock, response, outcome, instead, place, reduced = np.concatenate(recorder.events, axis=1)
    settled = np.where(outcome == OUTCOMES.index("unresolved"), 1, off)          # 1: not settled by the as-of date
    if recorder.resolved:
        who, how, when = np.concatenate(recorder.resolved, axis=1)
        outcome, settled = outcome.copy(), settled.copy()
        outcome[who], settled[who] = how, when                                   # ids count up from 0 within a batch
    assert (ids == np.arange(len(ids))).all()
    name = np.array(OUTCOMES)[outcome]
    bought = np.where(name == "substituted", instead, row)
    paid = price(world, plan, cfg, bought, np.minimum(settled, 0), None)[0]
    paid = np.where(reduced == 1, price(world, plan, cfg, row, off, np.full(len(row), 2))[0], paid)
    paid = np.where(np.isin(name, ["substituted", "shifted", "recovered"]), paid, 0.)
    return pd.DataFrame({
        "request_date": day(world, off), "sku_id": sku[row], "unit": unit, "cause": np.array(CAUSES)[cause], "available_at_request": stock,
        "response": np.array(RESPONSES)[response], "outcome": name, "settled_date": pd.Series(day(world, settled)).where(settled <= 0),
        "bought_sku_id": pd.Series(np.where(paid > 0, sku[bought], 0), dtype="Int64").where(paid > 0),
        "store_id": pd.Series(np.where(place >= 0, store[place], 0), dtype="Int64").where(place >= 0),
        "intended_price": price(world, plan, cfg, row, off)[0], "realized_price": paid})


def measures(truth: EvaluationTruth) -> pd.DataFrame:
    """What became of online demand that could not be met, in units and money. Each unit is in exactly one row below the first.

    `intended_value` prices the item the customer wanted, on the day they wanted it. `realized_value` is what was paid in
    the end, for whatever was bought. Neither is incremental revenue: see `paired_effect`.
    """
    r = truth.requests
    out = r.assign(units=1).groupby("outcome").agg(units=("units", "sum"), intended_value=("intended_price", "sum"), realized_value=("realized_price", "sum"))
    out = out.reindex(list(OUTCOMES), fill_value=0)
    total = out.sum().to_frame("gross prevented").T
    return pd.concat([total, out]).rename_axis("measure").reset_index().astype({"units": "int64"})


def paired_effect(cfg: ControlledConfig, sku_ids, world: World | None = None) -> pd.DataFrame:
    """What revenue would have been if these SKUs had always been published while on sale, everything else equal.

    The same world is run twice with the same customers, wanting the same things on the same days. Only the catalog of
    the named SKUs differs, so the difference is caused by it, within this model. Rows: the SKUs themselves, the rest of
    their classes, and both. `net_change` in the last row is the enterprise effect, after substitution, store
    purchases, late purchases and the knock-on effect on stock.
    """
    world = world or load_world()
    cfg = replace(cfg, days=cfg.horizon)
    plan, sku = build_plan(world, cfg), world.products["sku_id"].to_numpy()
    target = np.flatnonzero(np.isin(sku, sku_ids))
    classes = np.unique(world.products["class_id"].to_numpy()[target])
    out = {}
    for name, x in (("actual", plan), ("always_published", plan.without_gaps(target))):
        got = assemble(cfg, world, x, execute(cfg, world, x, classes))
        for channel, df in (("store", got.store_transactions), ("online", got.online_transactions)):
            mine = df["sku_id"].isin(sku[target])
            out[f"{name}_{channel}"] = [df.loc[mine, "sales"].sum(), df.loc[~mine, "sales"].sum(), df["sales"].sum()]
    df = pd.DataFrame(out, index=pd.Index(["these SKUs", "rest of their classes", "enterprise"], name="scope")).round(2)
    df["net_change"] = (df["always_published_store"] + df["always_published_online"] - df["actual_store"] - df["actual_online"]).round(2)
    return df.reset_index()
