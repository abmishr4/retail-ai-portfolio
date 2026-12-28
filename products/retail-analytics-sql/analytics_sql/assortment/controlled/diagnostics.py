"""Summary tables. `observed` uses only what a report could see; `hidden` needs the evaluation truth."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RESERVES
from .evaluation import EvaluationTruth, measures
from .observable import Observable
from .world import World

SPEEDS = ["1 slowest", "2", "3", "4 fastest"]
WAITING = ("launch lag", "content", "photography", "ready but unpublished", "unexplained delay")
CATALOG_SCENARIOS = {      # requested scenario -> hidden reasons that produce it
    "1 in stores before online": WAITING, "2 delayed by photography": ("photography",), "3 awaiting content": ("content", "variant published late"),
    "4 ready but unpublished": ("ready but unpublished",), "5 missing sizes or colors": ("variant published late", "partial interruption"),
    "6 temporary interruption": ("temporary",), "7 recurring interruption": ("recurring",), "8 missing, later published": (*WAITING, "backlog"),
    "9 intentional exclusion": ("store only",), "10 clearance": ("clearance",), "12 unexplained": ("unexplained interruption", "unexplained delay")}
ENOUGH = 20                # styles below which a scenario can be shown but not studied


def peak_stores(obs: Observable) -> pd.DataFrame:
    """Stores stocking each SKU today against the most it ever reached, using only days up to each date.

    `peak` on any day is a running maximum, so it never knows the future. It starts with the window, not the product.
    """
    i = obs.inventory_daily[["business_date", "sku_id", "stores_stocked", "stores_assigned"]]
    peak = i.groupby("sku_id")["stores_stocked"].cummax()
    last = i.assign(peak=peak)[i["business_date"] == i["business_date"].max()]
    return last.rename(columns={"stores_stocked": "now", "stores_assigned": "assigned"}).drop(columns="business_date").reset_index(drop=True)


def after_publication(obs: Observable, days: int = 28) -> pd.DataFrame:
    """Online sales in the first `days` days after each publication or restoration, or until the next status change.

    This is what was sold, not what publishing earned. Some of it would have been bought in a store, later or as another
    item anyway. `days_seen` is lower than `days` where the next change or the as-of date came first.
    """
    e = obs.publication_events.sort_values(["sku_id", "event_date"], ignore_index=True)
    end = obs.inventory_daily["business_date"].max() + pd.Timedelta(days=1)
    until = e.groupby("sku_id")["event_date"].shift(-1).fillna(end)
    e = e.assign(days_seen=(until - e["event_date"]).dt.days.clip(upper=days))[["sku_id", "event_date", "event_type", "days_seen"]]
    s = pd.merge_asof(obs.online_transactions[["business_date", "sku_id", "units", "sales"]].sort_values("business_date"), e.sort_values("event_date"),
                      left_on="business_date", right_on="event_date", by="sku_id")
    s = s[(s["business_date"] - s["event_date"]).dt.days < s["days_seen"]]
    sold = s.groupby(["sku_id", "event_date"], as_index=False)[["units", "sales"]].sum()
    out = e[e["event_type"].isin(["first_publication", "restoration"])].merge(sold, on=["sku_id", "event_date"], how="left")
    return out.fillna({"units": 0, "sales": 0.}).astype({"units": "int64"}).reset_index(drop=True)


def observed(obs: Observable, world: World) -> dict[str, pd.DataFrame | pd.Series]:
    i, s, w, c = obs.inventory_daily, obs.store_transactions, obs.online_transactions, obs.catalog_availability
    p = world.products.set_index("sku_id")
    today = i[i["business_date"] == i["business_date"].max()]
    held = today[~today["sku_id"].map(p["drop_ship"])]
    out = {}
    out["retailer"] = pd.Series({
        "SKUs": i["sku_id"].nunique(), "styles": p.loc[i["sku_id"].unique(), "style_id"].nunique(), "stores": s["store_id"].nunique(),
        "selling days": s["business_date"].nunique(), "store units": s["units"].sum(), "online units": w["units"].sum(),
        "store sales": s["sales"].sum(), "online sales": w["sales"].sum(), "store rows": len(s), "online rows": len(w)}).round(0).astype("int64")
    by = [df.groupby(df["sku_id"].map(p["class_id"]))["sales"].sum() for df in (s, w)]
    out["class online share"] = (by[1] / by[0].add(by[1], fill_value=0)).describe(percentiles=[.1, .5, .9]).drop("count").round(3)

    pairs = held["stores_carrying"].sum()
    out["stock"] = pd.Series({
        "store units today": held["store_on_hand_units"].sum(), "units per carrying store": held["store_on_hand_units"].sum() / pairs,
        "out of stock, share of carrying stores today": 1 - held["stores_stocked"].sum() / pairs,
        "out of stock, average day": 1 - i["stores_stocked"].sum() / i["stores_carrying"].sum(),
        "SKUs with no stock anywhere today": int(((held["store_on_hand_units"] == 0) & (held["dc_on_hand_units"] == 0)).sum()),
        "store deliveries from DCs": i["store_receipts"].sum(), "vendor deliveries to DCs": i["dc_receipts"].sum(),
        "sold outside the assortment": i["sell_through_units"].sum(), "of store units": i["sell_through_units"].sum() / i["store_sales_units"].sum()}).round(3)
    out["stock depth"] = (held["store_on_hand_units"] / held["stores_carrying"].where(held["stores_carrying"] > 0)).quantile([.05, .25, .5, .75, .95]).round(2)
    units, places = ["store_on_hand_units", *(f"available_r{k}" for k in RESERVES[1:])], ["stores_stocked", *(f"stores_above_r{k}" for k in RESERVES[1:])]
    out["reserve"] = pd.DataFrame({"reserve": RESERVES, "available units": [held[x].sum() for x in units], "SKUs available": [(held[x] > 0).sum() for x in units],
                                   "median stores": [held[x].median() for x in places]})
    now = c[c["effective_to"].isna() & c["is_active"]]
    gone = now[~now["is_online"]]
    size = p.loc[i["sku_id"].unique()].groupby("style_id").size()
    off = gone["sku_id"].map(p["style_id"]).value_counts()
    active = now["sku_id"].map(p["style_id"]).value_counts()
    out["catalog today"] = pd.Series({
        "active SKUs": len(now), "offline SKUs": len(gone), "offline styles": len(off), "offline in part": int((off < active.reindex(off.index)).sum()),
        "restricted SKUs": int(now["restriction_category"].notna().sum()), "styles": len(size)})
    out["events"] = obs.publication_events["event_type"].value_counts()
    stage = obs.onboarding_history
    out["stage of offline SKUs today"] = stage[stage["effective_to"].isna() & stage["sku_id"].isin(gone["sku_id"])]["stage"].value_counts()
    spells = c[c["is_active"] & ~c["is_online"]]
    days = (spells["effective_to"].fillna(world.as_of + pd.Timedelta(days=1)) - spells["interval_from"]).dt.days
    out["gap days"] = days.describe(percentiles=[.1, .25, .5, .75, .9]).round(1)
    return out


def speed(truth: EvaluationTruth, column: str = "online_rate") -> pd.Series:
    """Quarter of each SKU by hidden demand."""
    t = truth.products.set_index("sku_id")[column]
    return pd.qcut(t.rank(method="first"), 4, labels=SPEEDS).astype(str)


def scenario_coverage(obs: Observable, truth: EvaluationTruth, world: World) -> pd.DataFrame:
    """The requested catalog scenarios. "fast" counts styles with a SKU in the top quarter of hidden online demand."""
    d = truth.gap_days.assign(style=truth.gap_days["sku_id"].map(world.products.set_index("sku_id")["style_id"]), speed=truth.gap_days["sku_id"].map(speed(truth)))
    rows = []
    for name, reasons in CATALOG_SCENARIOS.items():
        x = d[d["scenario"].isin(reasons)]
        x = x[x["effective_to"].notna()] if name.startswith("8") else x
        rows.append((name, x["style"].nunique(), x["sku_id"].nunique(), int(x["effective_to"].isna().sum()), x.loc[x["speed"] == SPEEDS[-1], "style"].nunique()))
    e = obs.publication_events
    e = e[e["event_type"] == "discontinuation"]["sku_id"]
    rows.append(("11 discontinuation", e.map(world.products.set_index("sku_id")["style_id"]).nunique(), len(e), 0, 0))
    out = pd.DataFrame(rows, columns=["scenario", "styles", "SKUs", "open_today", "fast"])
    out["status"] = np.select([out["styles"] >= ENOUGH, out["styles"] > 0], ["supported", "thin"], "absent")
    return out.iloc[np.argsort([int(x.split()[0]) for x in out["scenario"]])].reset_index(drop=True)


def hidden(obs: Observable, truth: EvaluationTruth, world: World) -> dict[str, pd.DataFrame]:
    out = {}
    label = truth.products.set_index("sku_id")["pattern"]
    peak = peak_stores(obs).assign(pattern=lambda x: x["sku_id"].map(label))
    peak = peak[~peak["sku_id"].map(world.products.set_index("sku_id")["drop_ship"])]
    out["distribution"] = peak.assign(ratio=peak["now"] / peak["peak"].where(peak["peak"] > 0)).groupby("pattern").agg(
        SKUs=("sku_id", "size"), assigned=("assigned", "median"), now=("now", "median"), peak=("peak", "median"), now_over_peak=("ratio", "median")).round(2)
    i = obs.inventory_daily
    rate = i.groupby(i["sku_id"].map(label))[["stores_stocked", "stores_carrying"]].sum()
    out["out of stock by pattern"] = (1 - rate["stores_stocked"] / rate["stores_carrying"].where(rate["stores_carrying"] > 0)).round(3).to_frame("share")

    first = truth.online_demand["business_date"].min()
    d = truth.gap_days.assign(speed=truth.gap_days["sku_id"].map(speed(truth)))
    d = d.assign(days=(d["effective_to"].fillna(world.as_of + pd.Timedelta(days=1)) - d["effective_from"]).dt.days)
    alive = i.groupby(i["sku_id"].map(speed(truth)))["sku_id"].agg(sku_days="size", SKUs="nunique")
    out["gaps by demand"] = d.groupby("speed").agg(gaps=("days", "size"), SKUs_with_gap=("sku_id", "nunique"), gap_days=("days", "sum")).join(alive).assign(
        share_of_SKUs=lambda x: (x["SKUs_with_gap"] / x["SKUs"]).round(3))
    now = d[d["effective_to"].isna()]
    fast = d["speed"] == SPEEDS[-1]
    style = world.products.set_index("sku_id")["style_id"]
    out["scenarios"] = d.groupby("scenario").agg(gaps=("days", "size"), SKUs=("sku_id", "nunique"), median_days=("days", "median")).join(
        d.assign(s=d["sku_id"].map(style)).groupby("scenario")["s"].nunique().rename("styles")).join(now.groupby("scenario").size().rename("open_today")).join(
        d[fast].groupby("scenario")["sku_id"].nunique().rename("fastest_quarter_SKUs")).fillna(0).astype({"open_today": int, "fastest_quarter_SKUs": int})
    out["coverage"] = scenario_coverage(obs, truth, world)
    fast = i["sku_id"].map(speed(truth))
    out["nothing to promise online"] = (i["available_to_promise"] == 0)[~i["sku_id"].map(world.products.set_index("sku_id")["drop_ship"])].groupby(fast).agg(
        SKU_days="sum", share="mean").round(4)
    out["outcomes"] = measures(truth)
    out["outcomes by cause"] = pd.crosstab(truth.requests["cause"], truth.requests["outcome"], margins=True)
    q, sd = truth.online_demand, truth.store_demand
    out["demand"] = pd.DataFrame({"intended": [q["intended_units"].sum(), sd["intended_units"].sum()], "completed at once": [q["completed_units"].sum(), sd["completed_units"].sum()]},
                                 index=[f"online, from {first.date()}", "store"])
    x, y = speed(truth, "store_rate"), speed(truth, "online_rate")
    out["store by online demand"] = pd.crosstab(x.rename("store"), y.rename("online"))
    return out
