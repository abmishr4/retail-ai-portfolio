"""Three small worked examples for the report, taken from the controlled simulation.

They use the simulation's observable tables only, the ones a real business would have. Nothing here is mixed with the
retailer behind the report, and the hidden truth is never read. The pipeline runs this once; the page reads the result.
"""
from __future__ import annotations

import pandas as pd

from retail_core import db

from .controlled.config import ControlledConfig
from .controlled.observable import Observable, simulate

CLASS_ID = 112          # sneakers sell all year, so a season can't explain a product leaving stores
SHARE_DAYS = 7
FOLLOW_DAYS = 30
FEW_STORES = (10, 20)   # a store count at which a narrow range and a shrinking one look the same
STEADY, SHRUNK = .9, .4
MIN_GAP_DAYS = 14
DAY = pd.Timedelta(days=1)


def _date(d) -> str:
    return d.date().isoformat()


def store_peaks(obs: Observable) -> pd.DataFrame:
    """Each SKU's stores with stock on the last day, and the most it has had on any day so far."""
    d = obs.inventory_daily.sort_values(["sku_id", "business_date"])
    last = d.groupby("sku_id").tail(1).set_index("sku_id")
    top = d[d["stores_stocked"] == d.groupby("sku_id")["stores_stocked"].transform("max")].groupby("sku_id").tail(1).set_index("sku_id")      # last day at the peak
    out = pd.DataFrame({"now": last["stores_stocked"], "peak": top["stores_stocked"], "peak_date": top["business_date"],
                        "clearance": last["clearance_units"] > 0, "last_day": last["business_date"], "first_day": d.groupby("sku_id")["business_date"].min()})
    return out.assign(kept=out["now"] / out["peak"])


def pick_pair(obs: Observable, stores: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Two SKUs in as many stores today: one that never had many more, in a single region, and one that had far more."""
    s, end = store_peaks(obs), obs.inventory_daily["business_date"].max()
    s = s[(s["last_day"] == end) & (s["first_day"] == obs.first_day) & ~s["clearance"] & s["now"].between(*FEW_STORES)]      # same history, full price
    a = obs.store_assortment
    a = a[a["effective_to"].isna()].merge(stores[["store_id", "region"]], on="store_id")
    region = a.groupby("sku_id")["region"].agg(lambda x: x.iloc[0] if x.nunique() == 1 else None)
    s = s.assign(region=region.reindex(s.index)).rename_axis("sku_id").reset_index()
    pairs = s[(s["kept"] >= STEADY) & s["region"].notna()].merge(s[s["kept"] <= SHRUNK], on="now", suffixes=("_a", "_b"))
    if pairs.empty:
        raise ValueError("no pair of SKUs to compare")
    one = pairs.sort_values(["kept_b", "sku_id_a", "sku_id_b"]).iloc[0]
    return tuple(s.set_index("sku_id", drop=False).loc[one[f"sku_id_{x}"]] for x in "ab")


def pick_restored(obs: Observable) -> tuple[int, pd.Timestamp, pd.Timestamp]:
    """The latest SKU put back online with a full follow-up period, on sale throughout, and its last store sale day while missing."""
    end = obs.inventory_daily["business_date"].max()
    e, c, s = obs.publication_events, obs.catalog_availability, obs.store_transactions
    e = e[(e["event_type"] == "restoration") & (e["previous_state_duration"] >= MIN_GAP_DAYS) & (e["event_date"] + FOLLOW_DAYS * DAY <= end)]
    for x in e.sort_values(["event_date", "sku_id"], ascending=[False, True]).itertuples():
        after = c[(c["sku_id"] == x.sku_id) & (c["effective_from"] <= x.event_date) & (c["effective_to"].isna() | (c["effective_to"] > x.event_date + FOLLOW_DAYS * DAY))]
        gone = x.event_date - int(x.previous_state_duration) * DAY
        mine = s[(s["sku_id"] == x.sku_id) & (s["business_date"] >= max(gone, obs.first_day + (SHARE_DAYS - 1) * DAY)) & (s["business_date"] < x.event_date)]
        if after["is_purchasable"].any() and len(mine) and mine["price_type"].eq("REGULAR").all():
            return int(x.sku_id), x.event_date, mine["business_date"].max()
    raise ValueError("no restored SKU with a full follow-up period")


def summarize(obs: Observable, products: pd.DataFrame, stores: pd.DataFrame) -> dict:
    """Expects the observable tables of one class."""
    style = products.set_index("sku_id")
    end = obs.inventory_daily["business_date"].max()
    pair = [{"sku_id": int(x["sku_id"]), "style_name": style.at[x["sku_id"], "style_name"], "region": x["region"], "stores_now": int(x["now"]), "stores_peak": int(x["peak"]),
             "peak_date": _date(x["peak_date"]), "retention": float(x["kept"])} for x in pick_pair(obs, stores)]
    pair[1]["region"] = None       # the second is chosen for its past, not its place

    sku, live, day = pick_restored(obs)
    first = day - (SHARE_DAYS - 1) * DAY
    sold = {}
    for channel, t in (("store", obs.store_transactions), ("online", obs.online_transactions)):
        sold[channel] = round(float(t.loc[t["business_date"].between(first, day), "sales"].sum()), 2)
    s, o = obs.store_transactions, obs.online_transactions
    store_sales = round(float(s.loc[(s["sku_id"] == sku) & (s["business_date"] == day), "sales"].sum()), 2)
    share = sold["online"] / (sold["online"] + sold["store"])
    after = o[(o["sku_id"] == sku) & (o["business_date"] > live) & (o["business_date"] <= live + FOLLOW_DAYS * DAY)]
    return {
        "source": "controlled simulation", "simulation": obs.simulation, "class_name": style.at[sku, "class_name"], "as_of": _date(end), "history_from": _date(obs.first_day),
        "comparison": pair,
        "estimate": {"sku_id": sku, "style_name": style.at[sku, "style_name"], "date": _date(day), "store_sales": store_sales,
                     "class_from": _date(first), "class_to": _date(day), "class_online_sales": sold["online"], "class_store_sales": sold["store"],
                     "online_share": share, "missed_sales": store_sales * share},
        "restored": {"sku_id": sku, "published": _date(live), "from": _date(live + DAY), "to": _date(live + FOLLOW_DAYS * DAY), "days": FOLLOW_DAYS,
                     "online_sales": round(float(after["sales"].sum()), 2), "online_units": int(after["units"].sum())}}


def build() -> dict:
    """One class of the 24-month simulation. Classes don't affect each other, so it equals that part of a full run."""
    return summarize(simulate(ControlledConfig(), class_ids=[CLASS_ID]), db.query("select sku_id, style_name, class_name from dim_product"),
                     db.query("select store_id, region from dim_store"))
