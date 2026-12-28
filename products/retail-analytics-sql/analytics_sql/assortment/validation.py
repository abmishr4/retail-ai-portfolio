"""Consistency checks. They show that the history agrees with itself and with the frozen tables, not that it is true."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import CONTRACTS, EVENTS, HORIZON, PROVENANCE, RESERVES, RESTRICTIONS, STAGES
from .events import clip
from .source import Sources


def _intervals(df: pd.DataFrame) -> dict[str, int]:
    df = df.sort_values(["sku_id", "effective_from"])
    following = df.groupby("sku_id")["effective_from"].shift(-1)
    last = following.isna()
    return {"empty_or_reversed": int((df["effective_to"] <= df["effective_from"]).sum()),
            "overlaps": int((~last & (df["effective_to"].isna() | (df["effective_to"] > following))).sum()),
            "holes": int((~last & (df["effective_to"] < following)).sum())}


def check_inventory(inv: pd.DataFrame, src: Sources, parts: int | None = None) -> dict[str, int]:
    """Counts of violations. Everything should be zero. SKUs are checked a part at a time to limit memory."""
    parts = parts or min(1 + len(inv) // 300_000, 10)      # small tables gain nothing from being split
    cuts = [x[0] for x in np.array_split(src.products["sku_id"].to_numpy(), min(parts, len(src.products)))][1:]
    sku = inv["sku_id"].to_numpy()
    where, first = np.searchsorted(cuts, sku, side="right"), inv["business_date"].min()
    total: dict[str, int] = {}
    for i in range(len(cuts) + 1):
        def part(df, i=i):
            return df[np.searchsorted(cuts, df["sku_id"], side="right") == i]
        for k, v in _check_inventory(inv[where == i], first, src.as_of, part(src.products), part(src.snapshot), part(src.consumption)).items():
            total[k] = total.get(k, 0) + v
    return total


def _check_inventory(inv, first, as_of, products, snapshot, consumption) -> dict[str, int]:
    r = {}
    flow = inv["store_opening_units"] + inv["store_receipts"] + inv["store_adjustments"] - inv["store_sales_units"] - inv["store_fulfilled_units"]
    r["store_balance"] = int((flow != inv["store_on_hand_units"]).sum())
    flow = inv["dc_opening_units"] + inv["dc_receipts"] - inv["dc_to_store_units"] - inv["dc_online_units"]
    r["dc_balance"] = int((flow != inv["dc_on_hand_units"]).sum())
    prior = inv.groupby("sku_id")[["store_on_hand_units", "dc_on_hand_units"]].shift()
    known = prior["store_on_hand_units"].notna()
    r["opening_is_not_yesterdays_close"] = int((known & ((prior["store_on_hand_units"] != inv["store_opening_units"]) | (prior["dc_on_hand_units"] != inv["dc_opening_units"]))).sum())
    numbers = inv.drop(columns=["business_date", "sku_id", "store_adjustments"])
    r["negative"] = int((numbers < 0).any(axis=1).sum())
    units = ["store_on_hand_units"] + [f"available_r{k}" for k in RESERVES[1:]]
    places = ["stores_open", "stores_carrying", "stores_stocked"] + [f"stores_above_r{k}" for k in RESERVES[1:]]
    for name, cols in (("reserve_units_not_falling", units), ("store_counts_out_of_order", places)):
        r[name] = int(sum((inv[b] > inv[a]).sum() for a, b in zip(cols, cols[1:], strict=False)))
    for name, part, whole in (("inferred_above_carrying", "stores_carrying_inferred", "stores_carrying"), ("vendor_above_pass_through", "vendor_direct_units", "pass_through_units"),
                              ("clearance_sales_above_sales", "clearance_sales_units", "store_sales_units")):
        r[name] = int((inv[part] > inv[whole]).sum())
    r["clearance_above_stock"] = int((inv["clearance_units"] > inv["store_on_hand_units"]).sum())
    life = products.set_index("sku_id")
    launch, gone = inv["sku_id"].map(life["launch_date"]), inv["sku_id"].map(life["discontinue_date"])
    r["outside_sku_life"] = int(((inv["business_date"] < launch) | (inv["business_date"] >= gone)).sum())
    r["future_dated"] = int((inv["business_date"] > as_of).sum())
    # Frozen inputs: today's stock and every unit consumed.
    now = inv[inv["business_date"] == as_of].set_index("sku_id")
    for dc, col in ((False, "store_on_hand_units"), (True, "dc_on_hand_units")):
        want = snapshot[snapshot["is_dc"] == dc].groupby("sku_id")["units"].sum()
        r[f"snapshot_{'dc' if dc else 'store'}"] = int((now[col].sub(want, fill_value=0) != 0).sum())
    snap = snapshot[~snapshot["is_dc"]]
    for k in RESERVES:
        want = (snap["units"] - k).clip(lower=0).groupby(snap["sku_id"]).sum()
        r[f"snapshot_reserve_{k}"] = int((now[units[k]].sub(want, fill_value=0) != 0).sum())
    want = snap.groupby("sku_id").size()
    r["snapshot_carrying"] = int((now["stores_carrying"].sub(want, fill_value=0) != 0).sum())
    c = consumption[consumption["day"].between(first, as_of)]
    for kind, col in (("sale", "store_sales_units"), ("fulfilled", "store_fulfilled_units"), ("dc_online", "dc_online_units")):
        want = c[c["kind"] == kind].groupby(["day", "sku_id"])["units"].sum().rename_axis(["business_date", "sku_id"])
        have = inv.loc[inv[col] != 0, ["business_date", "sku_id", col]].set_index(["business_date", "sku_id"])[col]
        if kind == "sale":
            r["clearance_sales"] = abs(int(c["clearance_units"].sum()) - int(inv["clearance_sales_units"].sum()))
        r[f"consumption_{kind}"] = int((want.sub(have, fill_value=0) != 0).sum())     # SKU-days that differ
    return r


def check_catalog(cat: pd.DataFrame, src: Sources) -> dict[str, int]:
    r = _intervals(cat)
    why = cat["restriction_category"]
    r["online_but_inactive"] = int((cat["is_online"] & ~cat["is_active"]).sum())
    r["purchasable_but_offline_or_restricted"] = int((cat["is_purchasable"] & (~cat["is_online"] | why.notna())).sum())
    r["unknown_restriction"] = int((why.notna() & ~why.isin(RESTRICTIONS)).sum())
    life = src.products.set_index("sku_id")
    launch, gone = cat["sku_id"].map(life["launch_date"]), cat["sku_id"].map(life["discontinue_date"])
    r["bad_provenance"] = int((~cat["state_provenance"].isin(PROVENANCE)).sum() + (cat["restriction_provenance"].notna() != why.notna()).sum())
    r["interval_start_after_window_start"] = int((cat["interval_from"] > cat["effective_from"]).sum())
    r["before_launch"] = int((cat["effective_from"] < launch).sum())
    r["active_after_discontinuation"] = int((cat["is_active"] & gone.le(src.as_of) & (cat["effective_to"].isna() | (cat["effective_to"] > gone))).sum())
    r["future_dated"] = int((cat["effective_from"] > src.as_of).sum() + (cat["effective_to"] > src.as_of).sum())
    now = cat[cat["effective_to"].isna()].set_index("sku_id")
    want = src.catalog.set_index("sku_id")
    want = want[want.index.map(life["launch_date"]) <= src.as_of]
    both = want.join(now[["is_active", "is_online", "interval_from"]].add_suffix("_now"))
    r["current_state"] = int(((both["is_active"] != both["is_active_now"]) | (both["is_online"] != both["is_online_now"])).sum())
    started = both["offline_since"].notna()
    r["offline_since"] = int((both.loc[started, "offline_since"].clip(lower=src.as_of - pd.Timedelta(days=HORIZON - 1)) != both.loc[started, "interval_from_now"]).sum())
    r["orders_while_unavailable"] = len(orders_while_unavailable(cat, src))
    return r


def orders_while_unavailable(cat: pd.DataFrame, src: Sources) -> pd.DataFrame:
    """Online order days that fall outside a purchasable interval."""
    o = src.online_orders[src.online_orders["day"] >= cat["effective_from"].min()]
    o = o.assign(day=o["day"].astype("datetime64[ns]")).sort_values("day")
    m = pd.merge_asof(o, cat.sort_values("effective_from"), left_on="day", right_on="effective_from", by="sku_id")
    return m[~m["is_purchasable"].eq(True) | (m["effective_to"] <= m["day"])]


def check_onboarding(stages: pd.DataFrame, cat: pd.DataFrame, src: Sources) -> dict[str, int]:
    r = _intervals(stages)
    r["unknown_stage"] = int((~stages["stage"].isin(STAGES)).sum())
    r["future_dated"] = int((stages["effective_from"] > src.as_of).sum() + (stages["effective_to"] > src.as_of).sum())
    # Published exactly while online: compare total days per SKU, and every start and end.
    until = src.as_of + pd.Timedelta(days=1)

    def days(df):
        return (df["effective_to"].fillna(until) - df["effective_from"]).dt.days.groupby(df["sku_id"]).sum()
    published, online = stages[stages["stage"] == "Published"], cat[cat["is_online"]]
    r["published_days_differ"] = int((days(published).sub(days(online), fill_value=0) != 0).sum())
    starts = published.merge(online, on=["sku_id", "effective_from"], how="left", indicator=True)
    r["published_without_catalog"] = int((starts["_merge"] != "both").sum())
    return r


def check_events(events: pd.DataFrame, cat: pd.DataFrame, first: pd.Timestamp) -> dict[str, int]:
    """Reads the whole-horizon catalog on the day of each event and the day before, without the code that derived the events."""
    c = cat.sort_values("effective_from").assign(
        status=lambda x: np.where(~x["is_active"], "discontinued", np.where(x["is_online"], "online", "offline")))

    def status_on(day):
        ask = pd.DataFrame({"sku_id": events["sku_id"], "day": day, "row": range(len(events))}).sort_values("day")
        found = pd.merge_asof(ask, c[["sku_id", "effective_from", "status"]], left_on="day", right_on="effective_from", by="sku_id")
        return found.sort_values("row")["status"].fillna("not_listed").to_numpy()
    ordered = c.sort_values(["sku_id", "effective_from"])
    changes = (ordered["status"] != ordered.groupby("sku_id")["status"].shift()) & (
        ordered.duplicated("sku_id") | (ordered["is_online"] & ~ordered["left_censored"])) & (ordered["effective_from"] >= first)
    return {"unknown_type": int((~events["event_type"].isin(EVENTS)).sum()),
            "wrong_previous_status": int((status_on(events["event_date"] - pd.Timedelta(days=1)) != events["previous_status"].to_numpy()).sum()),
            "wrong_new_status": int((status_on(events["event_date"]) != events["new_status"].to_numpy()).sum()),
            "before_window": int((events["event_date"] < first).sum()),
            "bad_provenance": int((~events[["event_provenance", "type_provenance"]].isin(PROVENANCE)).sum().sum()),
            "missing_or_extra": abs(int(changes.sum()) - len(events))}


def validate(history, src: Sources) -> dict[str, dict]:
    """All checks by dataset. A clean run has no schema problems and only zeros."""
    tables = history.tables()
    return {"schema": {name: CONTRACTS[name].problems(df) for name, df in tables.items()},
            "inventory": check_inventory(history.inventory, src), "catalog": check_catalog(history.catalog, src),
            "window": {"catalog_differs_from_horizon": int(not history.catalog.equals(clip(history.horizon_catalog, history.first_day)))},
            "onboarding": check_onboarding(history.onboarding, history.catalog, src),
            "publication": check_events(history.publication, history.horizon_catalog, history.first_day)}


def failures(report: dict[str, dict]) -> dict[str, object]:
    return {f"{group}.{name}": v for group, checks in report.items() for name, v in checks.items() if (len(v) if isinstance(v, list) else v)}


def boundary_mismatch(src: Sources) -> dict[str, object]:
    """The source suppresses orders one day before the catalog says a gap begins. Reported, never corrected."""
    since = src.catalog.dropna(subset=["offline_since"]).set_index("sku_id")["offline_since"]
    o = src.online_orders[src.online_orders["sku_id"].isin(since.index)]
    return {"skus": len(since), "offline_since": sorted({str(x.date()) for x in since}),
            "last_online_order": str(o["day"].max().date()) if len(o) else None,
            "orders_on_the_day_before": int((o["day"] == o["sku_id"].map(since) - np.timedelta64(1, "D")).sum())}
