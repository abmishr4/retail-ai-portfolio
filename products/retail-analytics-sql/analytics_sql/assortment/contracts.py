"""Settings, dataset contracts and scenario vocabulary. Grain, column types and meaning are declared here only."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

RESERVES = (0, 1, 2, 3, 4, 5)
STAGES = ("Product setup", "Attribute enrichment", "Content preparation", "Photography", "Digital validation",
          "Approval", "Ready to publish", "Published", "Intentionally excluded", "Unknown")
RESTRICTIONS = ("store_only", "temporary_hold")
EVENTS = ("first_publication", "publication_history_unknown", "removal", "repeat_removal", "restoration", "discontinuation")
PATTERNS = ("stable", "expanding", "contracting", "regional_rollout", "seasonal")
RANGING_METHODS = ("evidence", "pattern")
HORIZON = 731        # days of history that are always generated; `days` only chooses how much of it is returned
MAX_LOOKBACK = 90    # days read before the horizon, for trailing measures

# How a value is known, from strongest to weakest.
OBSERVED = "observed"              # stated by a frozen source table, or a plain sum of its rows
DERIVED = "derived"                # follows from observed facts by a rule, with nothing assumed
RECONSTRUCTED = "reconstructed"    # an assumption that fills history the sources don't record
SIMULATED = "simulated"            # invented by a random draw
PROVENANCE = (OBSERVED, DERIVED, RECONSTRUCTED, SIMULATED)


@dataclass(frozen=True)
class AssortmentConfig:
    """Every simulated quantity depends only on the seed, these settings and the frozen source tables."""
    seed: int = 7
    days: int = HORIZON                # days returned, ending on the as-of date; never changes what happened on them
    reserve: int = 2                   # units per store held back in `available_units`; 0 to 5
    ranging_method: str = "evidence"   # "pattern" lets a pattern contradict sales: it demonstrates the contract only
    pattern_shares: dict = field(default_factory=lambda: {
        "stable": .55, "expanding": .15, "contracting": .22, "regional_rollout": .08})
    intermittent_share: float = .12    # SKUs replenished every 8 weeks instead of every 1, 2 or 4
    shrink_rate: float = .01           # simulated losses, as a share of units consumed
    clearance_days: int = 28           # trailing window for the clearance share
    outage_share: float = .5           # styles for which a historical outage is proposed
    onboarding_delay_share: float = .6  # newly launched styles for which a publication delay is proposed
    restricted_gap_share: float = .1   # styles offline today that are treated as intentionally excluded

    def __post_init__(self):
        if self.reserve not in RESERVES:
            raise ValueError(f"reserve must be one of {RESERVES}")
        for name, low, high in (("seed", 0, 2 ** 63 - 1), ("days", 1, HORIZON), ("clearance_days", 1, MAX_LOOKBACK)):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or not low <= v <= high:
                raise ValueError(f"{name} must be a whole number between {low} and {high}")
        if self.ranging_method not in RANGING_METHODS:
            raise ValueError(f"ranging_method must be one of {RANGING_METHODS}")
        for name in ("intermittent_share", "shrink_rate", "outage_share", "onboarding_delay_share", "restricted_gap_share"):
            if not 0 <= getattr(self, name) <= 1:      # also refuses NaN
                raise ValueError(f"{name} must be between 0 and 1")
        shares = self.pattern_shares
        if set(shares) - set(PATTERNS) or not all(v >= 0 for v in shares.values()) or not abs(sum(shares.values()) - 1) <= 1e-9:
            raise ValueError("pattern_shares must use known patterns, be zero or more and add up to 1")


@dataclass(frozen=True)
class Contract:
    name: str
    grain: tuple[str, ...]
    columns: dict[str, str]            # column -> kind: date, int, bool or text
    nullable: tuple[str, ...] = ()

    def problems(self, df: pd.DataFrame) -> list[str]:
        if list(df.columns) != list(self.columns):
            return [f"{self.name}: columns are {list(df.columns)}"]
        test = {"date": pd.api.types.is_datetime64_any_dtype, "int": pd.api.types.is_integer_dtype,
                "bool": pd.api.types.is_bool_dtype,
                "text": lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)}
        out = [f"{self.name}.{c} is not {kind}" for c, kind in self.columns.items() if not test[kind](df[c])]
        out += [f"{self.name}.{c} has nulls" for c in self.columns if c not in self.nullable and df[c].isna().any()]
        if df.duplicated(list(self.grain)).any():
            out.append(f"{self.name}: duplicate {self.grain}")
        return out


INVENTORY = Contract("inventory_daily", ("business_date", "sku_id"), {
    "business_date": "date", "sku_id": "int",
    "store_opening_units": "int",      # store stock at the start of the day
    "store_receipts": "int",           # units arriving at stores, including pass-through units
    "store_adjustments": "int",        # simulated shrink, zero or negative
    "store_sales_units": "int",        # observed: sold at the till
    "store_fulfilled_units": "int",    # observed: online units picked and fulfilled in a store
    "store_on_hand_units": "int",      # store stock at the close of the day
    "pass_through_units": "int",       # of the receipts: sold where the SKU was not ranged, received the same day
    "vendor_direct_units": "int",      # of the pass-through: items a vendor supplies, which stores never stock
    "clearance_sales_units": "int",    # observed: of the sales, units sold at a clearance price that day
    "clearance_units": "int",          # estimate: on-hand x trailing share of store units sold at clearance prices
    "clearance_known": "bool",         # false when no store sale in the trailing window supports the estimate
    "stores_open": "int",              # stores trading that day: the ceiling for the two counts below
    "stores_carrying": "int",          # stores where the SKU is ranged, in stock or not
    "stores_carrying_inferred": "int",   # of those: stores with no row in today's snapshot, known only from their sales
    "stores_stocked": "int",           # stores with at least one unit
    "available_units": "int",          # sum over stores of max(on hand - reserve, 0), at the configured reserve
    "stores_above_reserve": "int",
    **{f"available_r{k}": "int" for k in RESERVES if k},   # reserve 0 is store_on_hand_units
    **{f"stores_above_r{k}": "int" for k in RESERVES if k},   # reserve 0 is stores_stocked
    "dc_opening_units": "int",
    "dc_receipts": "int",
    "dc_to_store_units": "int",
    "dc_online_units": "int",          # observed: online units shipped from a distribution center
    "dc_on_hand_units": "int",
})
CATALOG = Contract("catalog_availability", ("sku_id", "effective_from"), {
    "sku_id": "int", "effective_from": "date", "effective_to": "date",   # from is included, to is not; empty = still open
    "is_active": "bool", "is_online": "bool", "is_purchasable": "bool", "restriction_category": "text",
    "interval_from": "date",           # when the state began, even if that is before the window
    "left_censored": "bool",           # it began before the horizon, so `interval_from` is only the latest it can be
    "offline_episode": "int",          # numbered over the whole horizon; 0 when the SKU is not in an offline spell
    "state_provenance": "text",        # how the state is known for the whole interval
    "restriction_provenance": "text",  # how the reason is known; empty when no reason is given
    "observed_today": "bool",          # the interval is still open, so today's catalog row confirms its last day
}, ("effective_to", "restriction_category", "restriction_provenance"))
ONBOARDING = Contract("onboarding_history", ("sku_id", "effective_from"), {
    "sku_id": "int", "stage": "text", "effective_from": "date", "effective_to": "date",
    "interval_from": "date", "left_censored": "bool",
    "provenance": "text",              # how the stage is known
    "catalog_provenance": "text",      # how the catalog state behind it is known; empty before launch
}, ("effective_to", "catalog_provenance"))
PUBLICATION = Contract("publication_events", ("sku_id", "event_date"), {
    "sku_id": "int", "event_date": "date", "previous_status": "text", "new_status": "text", "event_type": "text",
    "previous_state_duration": "int",  # days; empty when nothing came before
    "duration_is_minimum": "bool",     # the earlier state began before the horizon, so the duration is a lower bound
    "history_is_partial": "bool",      # listed before the horizon: an earlier gap may exist, so "removal" may be a repeat
    "event_provenance": "text",        # how the change and its date are known
    "type_provenance": "text",         # how the label is known: it depends on the history before the event
    "previous_state_provenance": "text",   # how the earlier state, and so its duration, is known
}, ("previous_state_duration", "previous_state_provenance"))
# Provenance by column, because one inventory row mixes observed inputs with simulated stock.
INVENTORY_PROVENANCE = {c: SIMULATED for c in INVENTORY.columns} | dict.fromkeys(
    ("store_sales_units", "store_fulfilled_units", "dc_online_units", "clearance_sales_units", "vendor_direct_units"), OBSERVED) | dict.fromkeys(
    ("business_date", "sku_id", "stores_open", "clearance_known"), DERIVED) | dict.fromkeys(
    ("stores_carrying", "stores_carrying_inferred", "pass_through_units"), RECONSTRUCTED)
CONTRACTS = {c.name: c for c in (INVENTORY, CATALOG, ONBOARDING, PUBLICATION)}
