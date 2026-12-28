"""Checks. `validate` needs only observable data; `reconcile` also needs the evaluation truth. Every count should be zero."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONTRACTS, EVENT_TYPES, OUTCOMES, RESERVES, RESTRICTIONS, STAGES, VENDOR_NODE
from .observable import Observable
from .world import World


def _covered(rows: pd.DataFrame, spans: pd.DataFrame, by: list[str]) -> np.ndarray:
    """Whether each dated row falls inside an interval with the same keys."""
    ask = rows[["business_date", *by]].assign(at=np.arange(len(rows))).sort_values("business_date")
    got = pd.merge_asof(ask, spans.sort_values("effective_from")[[*by, "effective_from", "effective_to"]], left_on="business_date", right_on="effective_from", by=by)
    ok = got["effective_from"].notna() & ~(got["effective_to"] <= got["business_date"])
    out = np.zeros(len(rows), bool)
    out[got["at"]] = ok
    return out


def validate(obs: Observable, world: World) -> dict[str, int]:
    i, s, w, a, c = obs.inventory_daily, obs.store_transactions, obs.online_transactions, obs.store_assortment, obs.catalog_availability
    r = {f"schema.{name}": len(CONTRACTS[name].problems(df)) for name, df in ((n, getattr(obs, n)) for n in CONTRACTS)}

    def differ(name, x, y):
        r[name] = int((x != y).sum())
    differ("stock.store_balance", i["store_opening_units"] + i["store_receipts"] + i["store_direct_receipts"] - i["store_returned_units"] - i["store_disposed_units"]
           - i["store_lost_units"] - i["store_sales_units"] - i["store_fulfilled_units"], i["store_on_hand_units"])
    differ("stock.dc_balance", i["dc_opening_units"] + i["dc_receipts"] + i["dc_from_store_units"] + i["transit_diverted_units"] - i["dc_to_store_units"]
           - i["dc_online_units"] - i["dc_disposed_units"], i["dc_on_hand_units"])
    same = i["sku_id"].eq(i["sku_id"].shift())
    differ("stock.transit_balance", (i["in_transit_units"].shift(fill_value=0) + i["dc_to_store_units"] - i["store_receipts"] - i["transit_diverted_units"]
                                     - i["transit_disposed_units"])[same], i.loc[same, "in_transit_units"])
    for place in ("store", "dc"):
        differ(f"stock.{place}_opening_is_yesterdays_close", i[f"{place}_on_hand_units"].shift(fill_value=0)[same], i.loc[same, f"{place}_opening_units"])
    r["stock.negative"] = int((i.select_dtypes("number") < 0).any(axis=1).sum())
    units, places = ["store_on_hand_units", *(f"available_r{k}" for k in RESERVES[1:])], ["stores_stocked", *(f"stores_above_r{k}" for k in RESERVES[1:])]
    r["stock.reserve_out_of_order"] = int(sum((i[y] > i[x]).sum() for v in (units, places) for x, y in zip(v, v[1:], strict=False)))
    r["stock.reserve_steps"] = int(sum((i[units[k]] - i[units[k + 1]] != i[places[k]]).sum() for k in range(5)))     # one more unit held back, in every store that has it
    r["stock.store_counts"] = int(((i["stores_stocked"] > i["stores_carrying"]) | (i["stores_assigned"] > i["stores_carrying"]) | (i["stores_carrying"] > i["stores_open"])).sum())
    r["stock.promise_above_stock"] = int((i["available_to_promise"] > i["store_on_hand_units"] + i["dc_on_hand_units"]).sum())
    r["stock.clearance_above_stock"] = int((i["clearance_units"] > i["store_on_hand_units"]).sum())

    # Transactions and stock tell one story, and a unit is counted in one channel.
    def by_day(df):
        return df.groupby(["business_date", "sku_id"])["units"].sum()
    at = i.set_index(["business_date", "sku_id"])
    for name, got, want in (("store", by_day(s), at["store_sales_units"]), ("dc", by_day(w[w["ship_node"].between(900, 949)]), at["dc_online_units"]),
                            ("store_fulfilled", by_day(w[w["ship_node"] < 900]), at["store_fulfilled_units"]),
                            ("vendor", by_day(w[w["ship_node"] == VENDOR_NODE]), at["vendor_online_units"])):
        r[f"sales.{name}_differ_from_stock"] = int((got.sub(want[want != 0], fill_value=0) != 0).sum())
    r["sales.wrong_amount"] = int(sum(((df["unit_price"] * df["units"] - df["sales"]).abs() > .006).sum() for df in (s, w)))

    p = world.products.set_index("sku_id")
    launch, gone = p["launch_date"], p["discontinue_date"]
    for name, df in (("stock", i), ("store_sales", s), ("online_sales", w)):
        r[f"life.{name}"] = int(((df["business_date"] < df["sku_id"].map(launch)) | (df["business_date"] >= df["sku_id"].map(gone)) | (df["business_date"] > world.as_of)
                                 | (df["business_date"] < obs.first_day)).sum())
    last = i["business_date"] + pd.Timedelta(days=1) == i["sku_id"].map(gone)
    r["life.stock_after_the_end"] = int((i.loc[last, ["store_on_hand_units", "in_transit_units", "dc_on_hand_units"]].sum(axis=1) > 0).sum())
    st = world.stores.set_index("store_id")
    for name, df, col in (("store_sales", s, "business_date"), ("assortment", a, "effective_from")):
        r[f"life.closed_{name}"] = int(((df[col] < df["store_id"].map(st["open_date"])) | (df[col] >= df["store_id"].map(st["close_date"]))).sum())
    # Outside the assortment a store may only sell off what it had, and those units are declared.
    outside = s[~_covered(s, a, ["sku_id", "store_id"])]
    r["assortment.undeclared_sales"] = int(outside["units"].sum() - i["sell_through_units"].sum())
    r["assortment.not_at_clearance_price"] = int((outside["price_type"] != "CLEARANCE").sum())

    r["catalog.sales_while_unavailable"] = int((~_covered(w, c[c["is_purchasable"]], ["sku_id"])).sum())
    r["catalog.contradiction"] = int(((c["is_online"] & ~c["is_active"]) | (c["is_purchasable"] & ~c["is_online"]) | (c["is_purchasable"] & c["restriction_category"].notna())).sum())
    r["catalog.unknown_values"] = int((c["restriction_category"].notna() & ~c["restriction_category"].isin(RESTRICTIONS)).sum() + (~obs.onboarding_history["stage"].isin(STAGES)).sum()
                                      + (~obs.publication_events["event_type"].isin(EVENT_TYPES)).sum())
    for name, df, by in (("catalog", c, ["sku_id"]), ("onboarding", obs.onboarding_history, ["sku_id"]), ("assortment", a, ["sku_id", "store_id"])):
        later = df.groupby(by)["effective_from"].shift(-1)
        r[f"{name}.overlap_or_empty"] = int((later.notna() & (df["effective_to"].isna() | (df["effective_to"] > later))).sum() + (df["effective_to"] <= df["effective_from"]).sum())
        r[f"{name}.future"] = int((df["effective_from"] > world.as_of).sum() + (df["effective_to"] > world.as_of).sum())
    # While a product is on sale, "Published" and online are the same thing.
    stage = obs.onboarding_history[obs.onboarding_history["stage"] == "Published"].rename(columns={"effective_from": "business_date"})
    r["onboarding.published_but_offline"] = int((~_covered(stage, c[c["is_online"]], ["sku_id"])).sum())
    e = obs.publication_events
    live = c[c["is_online"]]
    r["events.online_disagrees"] = int((_covered(e.rename(columns={"event_date": "business_date"}), live, ["sku_id"]) != (e["new_status"] == "online")).sum())
    return r


def reconcile(obs: Observable, truth, world: World) -> dict[str, int]:
    """Every customer is counted once, and every recorded sale has a customer."""
    d, q, first = truth.online_demand, truth.requests, obs.first_day
    r = {"demand.not_completed_or_prevented": int((d["intended_units"] != d["completed_units"] + d.filter(like="prevented_").sum(axis=1)).sum())}
    asked = q.groupby(["request_date", "sku_id"]).size().rename_axis(["business_date", "sku_id"])
    short = d.set_index(["business_date", "sku_id"]).filter(like="prevented_").sum(axis=1)
    r["demand.requests_differ"] = int((asked.sub(short[short > 0], fill_value=0) != 0).sum())
    r["demand.duplicate_requests"] = int(q.duplicated(["request_date", "sku_id", "unit"]).sum())
    r["demand.unknown_outcome"] = int((~q["outcome"].isin(OUTCOMES)).sum())
    r["demand.unresolved_settled"] = int((q["settled_date"].isna() != (q["outcome"] == "unresolved")).sum())

    def count(df, date, sku):
        return df.groupby([df[date].rename("business_date"), df[sku].astype("int64").rename("sku_id")]).size()
    online = q[q["outcome"].isin(["substituted", "recovered"])]
    want = d.set_index(["business_date", "sku_id"])["completed_units"].add(count(online, "settled_date", "bought_sku_id"), fill_value=0)
    want = want[want.index.get_level_values(0) >= first]
    got = obs.online_transactions.groupby(["business_date", "sku_id"])["units"].sum()
    r["sales.online_units"] = int((want[want > 0].sub(got, fill_value=0) != 0).sum())
    s = truth.store_demand
    want = s.set_index(["business_date", "sku_id"])["completed_units"].add(count(q[q["outcome"] == "shifted"], "settled_date", "bought_sku_id"), fill_value=0)
    want = want[want.index.get_level_values(0) >= first]
    r["sales.store_units"] = int((want[want > 0].sub(obs.store_transactions.groupby(["business_date", "sku_id"])["units"].sum(), fill_value=0) != 0).sum())
    value = (d["completed_units"] * d["unit_price"])[d["business_date"] >= first].sum() + online.loc[online["settled_date"] >= first, "realized_price"].sum()
    r["sales.online_value_cents"] = round(abs(value - obs.online_transactions["sales"].sum()) * 100)

    p = world.products.set_index("sku_id")
    swap = q[q["outcome"] == "substituted"]
    bought = swap["bought_sku_id"].astype("int64")
    r["substitute.other_class"] = int((swap["sku_id"].map(p["class_id"]) != bought.map(p["class_id"])).sum())
    r["substitute.itself"] = int((swap["sku_id"] == bought).sum())
    c = obs.catalog_availability
    seen = pd.DataFrame({"business_date": swap["settled_date"], "sku_id": bought})[lambda x: x["business_date"] >= first]
    r["substitute.unavailable"] = int((~_covered(seen, c[c["is_purchasable"]], ["sku_id"])).sum())
    return r


def failures(report: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in report.items() if v}
