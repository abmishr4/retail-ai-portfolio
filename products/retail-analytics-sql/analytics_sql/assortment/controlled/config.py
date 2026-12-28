"""Settings and dataset contracts. Every number here is an invented assumption, not a measurement of any business."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

NAMESPACE = "controlled"
HORIZON = 731
RESERVES = (0, 1, 2, 3, 4, 5)
PATTERNS = ("chain_wide", "regional", "selected", "expanding", "contracting", "seasonal", "intermittent")
RESPONSES = ("substitute", "store", "defer", "lost")
CAUSES = ("catalog", "restriction", "inventory")
OUTCOMES = ("substituted", "shifted", "recovered", "lost", "unresolved")
RESTRICTIONS = ("store_only", "clearance_offline", "temporary_hold")
PRICE_TYPES = ("REGULAR", "PROMO", "CLEARANCE")
WORK = ("Product setup", "Attribute enrichment", "Content preparation", "Photography", "Digital validation", "Approval", "Ready to publish")
STAGES = (*WORK, "Published", "Intentionally excluded", "Unknown")
EVENT_TYPES = ("first_publication", "publication_history_unknown", "removal", "repeat_removal", "restoration", "discontinuation")
VENDOR_NODE = 950       # vendor-supplied items ship from the vendor and hold no stock in the simulation


@dataclass(frozen=True)
class ControlledConfig:
    seed: int = 11
    days: int = HORIZON                 # days returned, ending on the as-of date; never changes what happened on them
    horizon: int = HORIZON              # days simulated after the warm-up. A different value starts a different world
    warmup: int = 119                   # days simulated first and never returned, so the opening stock has worked through
    reserve: int = 2                    # units a store holds back from online orders
    reserve_by_class: dict = field(default_factory=dict)      # class_id -> reserve, where merchandise needs its own policy
    # ---- distribution
    pattern_shares: dict = field(default_factory=lambda: {
        "chain_wide": .34, "regional": .16, "selected": .12, "expanding": .10, "contracting": .10, "seasonal": .12, "intermittent": .06})
    sell_through_days: int = 28         # an exited store may sell what is left for this long, then returns it
    # ---- demand, in units a day
    demand_scale: float = 2.4           # an average SKU at full distribution, both channels
    style_spread: float = 1.0           # standard deviation of log demand between styles
    channel_spread: float = .8          # standard deviation of the style's log-odds of being bought online
    promo_lift: float = 2.0             # demand rises by this times the discount
    clearance_lift: float = 1.6
    clearance_discount: float = .4
    sparse_share: float = .10           # styles that sell a tenth as much
    emerging_share: float = .05         # styles whose demand grows about tenfold
    # ---- availability, by style
    delay_share: float = .40            # launches held up at one onboarding stage
    backlog_share: float = .04          # older styles that had not been published when the simulation opened
    variant_share: float = .10          # styles with some sizes or colors published later than the rest
    interruptions_per_year: float = .5
    recurring_share: float = .06        # styles interrupted eight times as often
    store_only_share: float = .03
    clearance_offline_share: float = .30
    # ---- supply
    shrink_rate: float = .0002          # chance a day that a unit on a shelf is lost
    supply_cut_share: float = .08       # styles whose vendor delivers short for four months
    vendor_fill: float = .6             # the least of an order a vendor delivers; the share is drawn between this and all of it
    store_cover_days: int = 14          # expected sales a store holds on top of its shelf minimum
    # ---- what a customer does when an online purchase can't take place
    response: dict = field(default_factory=lambda: {
        "catalog": {"substitute": .35, "store": .15, "defer": .10, "lost": .40},
        "restriction": {"substitute": .35, "store": .25, "defer": .05, "lost": .35},
        "inventory": {"substitute": .30, "store": .15, "defer": .20, "lost": .35}})
    same_style_share: float = .6        # of substitutes, how many first look within the style
    substitute_price_band: float = 2.0  # a substitute costs between 1/this and this times the intended item
    defer_days: tuple = (7, 28)         # days until the one retry

    def __post_init__(self):
        for name, low, high in (("seed", 0, 2 ** 63 - 1), ("horizon", 1, HORIZON), ("days", 1, self.horizon), ("warmup", 0, 365),
                                ("reserve", 0, 5), ("sell_through_days", 1, 365), ("store_cover_days", 0, 90)):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or not low <= v <= high:
                raise ValueError(f"{name} must be a whole number between {low} and {high}")
        if not all(isinstance(v, int) and 0 <= v <= 5 for v in self.reserve_by_class.values()):
            raise ValueError("reserve_by_class must hold whole numbers between 0 and 5")
        for name in ("sparse_share", "emerging_share", "delay_share", "backlog_share", "variant_share", "recurring_share", "store_only_share",
                     "clearance_offline_share", "shrink_rate", "supply_cut_share", "same_style_share", "clearance_discount", "vendor_fill"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("demand_scale", "style_spread", "channel_spread", "promo_lift", "clearance_lift", "interruptions_per_year"):
            if not 0 <= getattr(self, name) < 100:
                raise ValueError(f"{name} must be zero or more")
        if not self.substitute_price_band >= 1:
            raise ValueError("substitute_price_band must be 1 or more")
        if len(self.defer_days) != 2 or not 1 <= self.defer_days[0] <= self.defer_days[1]:
            raise ValueError("defer_days must be a first and last day, from 1")
        _shares("pattern_shares", self.pattern_shares, PATTERNS)
        if set(self.response) != set(CAUSES):
            raise ValueError(f"response needs one entry for each of {CAUSES}")
        for cause, shares in self.response.items():
            _shares(f"response[{cause}]", shares, RESPONSES)

    @property
    def simulation_id(self) -> str:
        return f"{NAMESPACE}-s{self.seed}-h{self.horizon}"


def _shares(name: str, shares: dict, known: tuple) -> None:
    if set(shares) - set(known) or not all(v >= 0 for v in shares.values()) or not abs(sum(shares.values()) - 1) <= 1e-9:
        raise ValueError(f"{name} must use {known}, be zero or more and add up to 1")


@dataclass(frozen=True)
class Contract:
    grain: tuple[str, ...]
    columns: tuple[str, ...]
    nullable: tuple[str, ...] = ()

    def problems(self, df: pd.DataFrame) -> list[str]:
        if tuple(df.columns) != self.columns:
            return [f"columns are {list(df.columns)}"]
        out = [f"{c} has nulls" for c in self.columns if c not in self.nullable and df[c].isna().any()]
        return out + ([f"duplicate {self.grain}"] if df.duplicated(list(self.grain)).any() else [])


# Observable tables. `simulation` names the world, so rows can't be mistaken for the frozen retailer's.
UNITS = (   # wide counts
    "store_opening_units", "store_on_hand_units", "clearance_units", *(f"available_r{k}" for k in RESERVES[1:]), "available_to_promise",
    "in_transit_units", "dc_opening_units", "dc_receipts", "dc_to_store_units", "dc_from_store_units", "dc_disposed_units", "dc_on_hand_units",
    "store_receipts", "store_direct_receipts", "store_returned_units", "store_disposed_units")
COUNTS = (  # narrow counts
    "store_lost_units", "store_sales_units", "sell_through_units", "store_fulfilled_units", "dc_online_units", "vendor_online_units", "transit_disposed_units",
    "transit_diverted_units", "stores_open", "stores_assigned", "stores_carrying", "stores_stocked", *(f"stores_above_r{k}" for k in RESERVES[1:]), "stores_selling")
CONTRACTS = {
    "inventory_daily": Contract(("business_date", "sku_id"), ("simulation", "business_date", "sku_id", *UNITS, *COUNTS)),
    "store_transactions": Contract(("business_date", "sku_id", "store_id", "price_type"),
                                   ("simulation", "business_date", "sku_id", "store_id", "price_type", "units", "unit_price", "sales")),
    "online_transactions": Contract(("business_date", "sku_id", "ship_node"),
                                    ("simulation", "business_date", "sku_id", "ship_node", "price_type", "units", "unit_price", "sales")),
    "store_assortment": Contract(("sku_id", "store_id", "effective_from"),
                                 ("simulation", "sku_id", "store_id", "effective_from", "effective_to", "left_censored"), ("effective_to",)),
    "catalog_availability": Contract(("sku_id", "effective_from"), (
        "simulation", "sku_id", "effective_from", "effective_to", "is_active", "is_online", "is_purchasable", "restriction_category", "interval_from",
        "left_censored", "offline_episode"), ("effective_to", "restriction_category")),
    "onboarding_history": Contract(("sku_id", "effective_from"),
                                   ("simulation", "sku_id", "stage", "effective_from", "effective_to", "interval_from", "left_censored"), ("effective_to",)),
    "publication_events": Contract(("sku_id", "event_date"), (
        "simulation", "sku_id", "event_date", "previous_status", "new_status", "event_type", "previous_state_duration", "duration_is_minimum",
        "history_is_partial"), ("previous_state_duration",)),
}
