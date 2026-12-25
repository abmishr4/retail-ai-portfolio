"""Semantic layer: the only metrics and dimensions the agent may compute.

Ratios are defined as ratios of sums and computed at query time, so an
"average order value" can never be produced by averaging averages.
"""
from __future__ import annotations

from dataclasses import dataclass

from retail_core import formatting as fmt


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    sql: str            # aggregate expression over `lines`
    kind: str           # money | count | ratio_money | ratio | pct
    source: str = "lines"
    decimals: int = 1   # shown for percentages

    def format(self, v) -> str:
        if self.kind == "money" or self.kind == "ratio_money":
            return fmt.money(v)
        if self.kind == "count":
            return fmt.count(v)
        if self.kind == "pct":
            return fmt.pct(v, self.decimals)
        return "n/a" if v is None else f"{v:.2f}"


METRICS: dict[str, Metric] = {m.key: m for m in [
    Metric("sales", "Sales", "sum(sales)", "money"),
    Metric("units", "Units", "sum(units)", "count"),
    Metric("orders", "Orders", "count(distinct order_id)", "count"),
    Metric("aov", "AOV", "sum(sales) / nullif(count(distinct order_id), 0)", "ratio_money"),
    Metric("aur", "AUR", "sum(sales) / nullif(sum(units), 0)", "ratio_money"),
    Metric("upt", "UPT", "sum(units) / nullif(count(distinct order_id), 0)", "ratio"),
    Metric("gm", "Gross margin", "sum(sales - cost)", "money"),
    Metric("gm_pct", "GM %", "sum(sales - cost) / nullif(sum(sales), 0)", "pct"),
    Metric("promo_share", "Promo share", "sum(case when price_type = 'PROMO' then sales else 0 end) / nullif(sum(sales), 0)", "pct"),
    Metric("clearance_share", "Clearance share",
           "sum(case when price_type = 'CLEARANCE' then sales else 0 end) / nullif(sum(sales), 0)", "pct"),
    Metric("visits", "Visits", "sum(visits)", "count", "traffic"),
    Metric("conversion", "Conversion", "sum(orders) / nullif(sum(visits), 0)", "pct", "traffic", 2),
    Metric("rpv", "Revenue per visit", "sum(demand_sales) / nullif(sum(visits), 0)", "ratio_money", "traffic"),
    Metric("short_pick_rate", "Short-pick rate", "sum(short_units) / nullif(sum(allocated_units), 0)", "pct", "shipments"),
]}

# Dimension -> column in `lines`. Order = drill priority in driver analysis.
DIMENSIONS = {
    "channel": "channel",
    "division": "division",
    "department": "department",
    "class": "class",
    "region": "region",
    "dma": "dma",
    "store": "store_name",
    "brand": "brand",
    "price_type": "price_type",
    "fulfillment_type": "fulfillment_type",
    "marketing_channel": "marketing_channel",
    "loyalty_tier": "loyalty_tier",
    "tier": "tier",
}
DIM_LABELS = {"channel": "Channel", "division": "Division", "department": "Department", "class": "Class",
              "region": "Region", "dma": "Market (DMA)", "store": "Store", "brand": "Brand",
              "price_type": "Price type", "fulfillment_type": "Fulfillment type",
              "marketing_channel": "Marketing channel", "loyalty_tier": "Loyalty tier", "tier": "Price tier"}
HIERARCHY = ["division", "department", "class"]


def where(filters: dict[str, str], date_col: str = "order_date") -> tuple[str, list]:
    """Parameterized WHERE fragment for validated filters (dimension -> value)."""
    parts, params = [], []
    for dim, val in filters.items():
        col = DIMENSIONS[dim]  # KeyError = programming error, filters are validated upstream
        parts.append(f"{col} = ?")
        params.append(val)
    return (" and ".join(parts) or "true"), params


def describe_scope(filters: dict[str, str]) -> str:
    if not filters:
        return "Total company"
    order = ["channel", "division", "department", "class", "brand", "region", "dma", "store", "price_type",
             "fulfillment_type", "marketing_channel", "loyalty_tier", "tier"]
    nice = {"ONLINE": "Online", "STORE": "Stores", "REGULAR": "Regular-price", "PROMO": "Promo", "CLEARANCE": "Clearance",
            "SHIP_TO_HOME": "Ship-to-home", "BOPIS": "Buy-online-pickup-in-store", "SHIP_FROM_STORE": "Ship-from-store",
            "DROP_SHIP": "Drop-ship", "IN_STORE": "In-store"}
    return " · ".join(nice.get(filters[k], filters[k]) for k in order if k in filters)


def scope_phrase(filters: dict[str, str], noun: str) -> str:
    """The scope as it reads in a sentence: 'Online Small Appliances sales in the Midwest'."""
    if not filters:
        return f"Total {noun}"
    front = {k: v for k, v in filters.items() if k not in ("region", "dma", "store", "marketing_channel", "loyalty_tier")}
    out = describe_scope(front).replace("Stores", "Store").replace(" · ", " ") + f" {noun}" if front else noun[:1].upper() + noun[1:]
    if "loyalty_tier" in filters:
        out += f" from {filters['loyalty_tier']} customers"
    if "marketing_channel" in filters:
        out += f" from {filters['marketing_channel']}"
    if "store" in filters:
        return out + f" at {filters['store']}"
    if "dma" in filters:
        return out + f" in {filters['dma']}"
    return out + (f" in the {filters['region']}" if "region" in filters else "")
