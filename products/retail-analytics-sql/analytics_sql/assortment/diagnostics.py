"""How far each part of the reconstruction can be trusted. Reports only: nothing here feeds back into the history."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import HORIZON
from .events import offline_episodes
from .inventory import store_lines
from .source import Sources

INFORMATIVE = 3     # sales expected and not seen; silence this long happens by chance about 1 time in 20
SUPPORT = ("vendor", "in_snapshot", "no_row_possible", "inferred", "unsupported")


def distribution_support(history, src: Sources) -> pd.DataFrame:
    """Units consumed at stores in the window, by pattern, kind of transaction and what supports the store carrying the SKU.

    vendor: supplied by a vendor, so stores never stock it. in_snapshot: the store has a row for it today.
    no_row_possible: the store has closed or the SKU is discontinued, so today can't confirm it. inferred: the store
    could have a row and has none, so the sale is the only evidence. unsupported: sold where it was not ranged.
    """
    r = history.ranging
    s, l_, day, units = store_lines(src)
    vendor = src.products["drop_ship"].to_numpy()[s]
    gone = src.products["discontinue_date"].le(src.as_of).to_numpy()[s] | src.stores["close_date"].le(src.as_of).to_numpy()[l_]
    support = np.select([vendor, ~r.covers(s, l_, day), r.listed[s, l_], gone], ["vendor", "unsupported", "in_snapshot", "no_row_possible"], "inferred")
    kind = src.consumption.loc[src.consumption["kind"] != "dc_online", "kind"].to_numpy()
    df = pd.DataFrame({"pattern": r.pattern[s], "outcome": r.outcome[s], "kind": kind, "support": support, "units": units})
    df = df[day >= (history.first_day - src.as_of).days]
    return df.groupby(["pattern", "outcome", "kind", "support"], as_index=False)["units"].sum()


def pattern_credibility(history) -> pd.DataFrame:
    """Proposed distribution patterns against sales. One row per pattern.

    informative: not contradicted, and at least INFORMATIVE sales were expected in the store-days it removes. expected_by_chance:
    how many informative SKUs there would be if none of the patterns were real and sales came at a steady pace. They don't
    (seasons, launches), so a small excess proves nothing.
    """
    r = history.ranging
    df = pd.DataFrame({"pattern": r.pattern, "outcome": r.outcome, "silent": r.silent_sales, "against": r.contradicting_units})
    df = df[df["outcome"] != "not proposed"]
    long = df["silent"] >= INFORMATIVE
    df = df.assign(contradicted=df["outcome"] == "contradicted", compatible=df["outcome"] == "compatible", testable=long,
                   informative=long & (df["outcome"] == "compatible"), expected_by_chance=np.exp(-df["silent"]).where(long, 0))
    return df.groupby("pattern").agg(proposed=("outcome", "size"), contradicted=("contradicted", "sum"), compatible=("compatible", "sum"),
                                     testable=("testable", "sum"), informative=("informative", "sum"), expected_by_chance=("expected_by_chance", "sum"),
                                     contradicting_units=("against", "sum")).reset_index()


def deferred_scenarios(history) -> pd.DataFrame:
    """Scenarios the contracts can hold but the frozen sales can't support. They belong in the separate evaluation (M1C)."""
    p = pattern_credibility(history).set_index("pattern")
    log = history.outage_log[history.outage_log["scenario"] == "onboarding_delay"]
    rows = [(x, "SKUs", *(int(p.at[x, c]) if x in p.index else 0 for c in ("proposed", "contradicted", "compatible"))) for x in ("regional_rollout", "expanding")]
    rows.append(("onboarding_delay", "proposals", len(log), int((log["outcome"] == "contradicted by an order").sum()), int((log["outcome"] == "kept").sum())))
    return pd.DataFrame(rows, columns=["scenario", "unit", "proposed", "contradicted", "compatible"]).assign(designation="deferred")


def snapshot_agreement(src: Sources) -> pd.DataFrame:
    """Share of units sold by stores that have no row today, by age. A real exit would make it fall toward today."""
    s, l_, day, units = store_lines(src)
    p, st, snap = src.products, src.stores, src.snapshot[~src.snapshot["is_dc"]]
    row = np.zeros((len(p), len(st)), bool)
    row[np.searchsorted(p["sku_id"], snap["sku_id"]), np.searchsorted(st["store_id"], snap["location_id"])] = True
    ok = (~p["drop_ship"] & ~p["discontinue_date"].le(src.as_of)).to_numpy()[s] & ~st["close_date"].le(src.as_of).to_numpy()[l_]
    age = pd.cut(-day[ok], [-1, 6, 27, 90, 365, HORIZON - 1], labels=["0-6 days", "7-27", "28-90", "91-365", "366-730"])
    df = pd.DataFrame({"age": age, "units": units[ok], "no_row": np.where(row[s, l_][ok], 0, units[ok])}).groupby("age", observed=True).sum()
    return df.assign(share=df["no_row"] / df["units"]).reset_index()


def outage_funnel(history, src: Sources) -> pd.Series:
    """Proposals, SKU intervals and events are different units; this keeps them apart. All cover the horizon."""
    log, cat = history.outage_log, history.horizon_catalog
    kept = log[log["outcome"] == "kept"]
    gaps = offline_episodes(cat, src.as_of)
    return pd.Series({
        "proposals": len(log), "styles_proposed": log["style_id"].nunique(), "sku_intervals_proposed": int(log["skus"].sum()),
        "proposals_kept": len(kept), "styles_kept": kept["style_id"].nunique(), "sku_intervals_kept": int(kept["skus"].sum()),
        "of_those_purchase_holds": int(kept.loc[kept["scenario"] == "temporary_hold", "skus"].sum()),
        "simulated_offline_spells": int((gaps["provenance"] == "simulated").sum()), "observed_offline_spells": int((gaps["provenance"] == "observed").sum())})


def outage_acceptance(log: pd.DataFrame) -> pd.DataFrame:
    """Share of proposals kept, by segment. Velocity is order days per SKU per week over the horizon, cut into quarters."""
    speed = pd.qcut(log["order_days_per_sku_week"].rank(method="first"), 4, labels=["1 slowest", "2", "3", "4 fastest"])
    cuts = {
        "sales velocity": speed.astype(str),
        "product age": pd.cut(log["age_days"], [-1, 90, 365, 730, np.inf], labels=["0-90 days", "91-365", "366-730", "over 730"]).astype(str),
        "SKUs in style": pd.cut(log["style_skus"], [0, 4, 8, np.inf], labels=["1-4", "5-8", "9 or more"]).astype(str),
        "outage duration": pd.cut(log["days"], [0, 14, 28, np.inf], labels=["up to 14 days", "15-28", "over 28"]).astype(str),
        "scenario": log["scenario"]}
    out = [log.assign(segment=by, kept=log["outcome"] == "kept").groupby("segment")["kept"].agg(proposals="size", kept="sum").reset_index().assign(dimension=name)
           for name, by in cuts.items()]
    out = pd.concat(out, ignore_index=True)
    return out.assign(rate=out["kept"] / out["proposals"])[["dimension", "segment", "proposals", "kept", "rate"]]


def clearance_status(history, src: Sources, lookback: int = 90) -> pd.DataFrame:
    """One row per SKU on the as-of date, keeping what was sold at clearance prices apart from what is thought to be on clearance.

    No source says which stock is marked down. `stock_status` is a proxy: "uncertain" means no store sale in the trailing
    window supports it either way. `is_purchasable_today` is online eligibility and has no bearing on clearance.
    """
    now = history.inventory[history.inventory["business_date"] == src.as_of].set_index("sku_id")
    c = src.consumption[(src.consumption["kind"] == "sale") & (src.consumption["day"] > src.as_of - pd.Timedelta(days=lookback))]
    out = pd.DataFrame(index=now.index)
    out["store_sales_units"] = c.groupby("sku_id")["units"].sum().reindex(now.index, fill_value=0)
    out["clearance_sales_units"] = c.groupby("sku_id")["clearance_units"].sum().reindex(now.index, fill_value=0)
    out["last_clearance_sale"] = c[c["clearance_units"] > 0].groupby("sku_id")["day"].max().reindex(now.index)
    out["store_on_hand_units"], out["clearance_units_today"] = now["store_on_hand_units"], now["clearance_units"]
    out["stock_status"] = np.select([now["store_on_hand_units"] == 0, ~now["clearance_known"], now["clearance_units"] > 0],
                                    ["no stock", "uncertain", "clearance (proxy)"], "not clearance (proxy)")
    today = history.catalog[history.catalog["effective_to"].isna()].set_index("sku_id")["is_purchasable"]
    out["is_purchasable_today"] = today.reindex(now.index)
    return out.reset_index()
