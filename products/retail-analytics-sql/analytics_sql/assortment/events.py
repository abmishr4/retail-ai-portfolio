"""Contract D and availability episodes. Derived from catalog intervals alone, so they can't disagree with them."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import CATALOG, DERIVED, PUBLICATION, RECONSTRUCTED, SIMULATED


def _status(catalog: pd.DataFrame) -> pd.Series:
    return catalog["is_online"].map({True: "online", False: "offline"}).where(catalog["is_active"], "discontinued")


def number_episodes(catalog: pd.DataFrame) -> pd.Series:
    """1, 2, 3... for each offline spell of a SKU and 0 elsewhere. Expects rows in SKU and date order."""
    off = _status(catalog) == "offline"
    starts = off & ~(off.shift(fill_value=False) & (catalog["sku_id"] == catalog["sku_id"].shift()))
    return starts.groupby(catalog["sku_id"]).cumsum().where(off, 0).astype("int64")


def clip(intervals: pd.DataFrame, first: pd.Timestamp) -> pd.DataFrame:
    """The part of an interval table from `first` on. `interval_from` and the episode number keep their original values."""
    out = intervals[intervals["effective_to"].isna() | (intervals["effective_to"] > first)].copy()
    out["effective_from"] = out["effective_from"].clip(lower=first)
    return out.reset_index(drop=True)


def _states(catalog: pd.DataFrame) -> pd.DataFrame:
    """Consecutive intervals with the same status joined together. A restriction alone changes no status."""
    c = catalog.sort_values(["sku_id", "effective_from"], ignore_index=True)
    c = c.assign(status=_status(c))
    new = (c["sku_id"] != c["sku_id"].shift()) | (c["status"] != c["status"].shift())
    s = c.groupby(new.cumsum()).agg(
        sku_id=("sku_id", "first"), status=("status", "first"), start=("interval_from", "first"), rows=("sku_id", "size"),
        left_censored=("left_censored", "first"), episode=("offline_episode", "first")).reset_index(drop=True)
    last = s["rows"].cumsum() - 1
    s["end"] = c["effective_to"].to_numpy()[last]
    for name in ("restriction_category", "restriction_provenance"):
        s[name] = c[name].to_numpy()[last]
    # A purchase hold inside an online spell is simulated, but the spell itself is not.
    s["provenance"] = np.where(s["status"] == "online", RECONSTRUCTED, c["state_provenance"].to_numpy()[last])
    return s


def publication_events(catalog: pd.DataFrame) -> pd.DataFrame:
    """One row per change of status, from the whole horizon. A SKU listed before it has no first-publication event."""
    s = _states(catalog)
    sku = s["sku_id"]
    before = s.groupby("sku_id")[["status", "start", "left_censored", "provenance"]].shift()
    online, offline = s["status"] == "online", s["status"] == "offline"
    opening = before["status"].isna()
    known = ~s.groupby("sku_id")["left_censored"].transform("first")
    seen = online.groupby(sku).cumsum() - online > 0
    removals = (offline & ~opening).groupby(sku).cumsum()
    kind = np.select(
        [opening & online & known, opening, online & seen, online & known, online, s["status"] == "discontinued", removals == 1],
        ["first_publication", "", "restoration", "first_publication", "publication_history_unknown", "discontinuation", "removal"],
        "repeat_removal")
    invented = s["provenance"] == SIMULATED
    earlier = invented.groupby(sku).cumsum() - invented > 0     # an invented gap came before
    # No source records a publication. The best a change can be is derived: from offline_since or the discontinuation date.
    event = np.select([invented | before["provenance"].eq(SIMULATED) & online, ~online & ~opening], [SIMULATED, DERIVED], RECONSTRUCTED)
    label = np.select([(event == SIMULATED) | (kind == "repeat_removal") & earlier, kind == "discontinuation"], [SIMULATED, DERIVED], RECONSTRUCTED)
    out = pd.DataFrame({
        "sku_id": sku.astype("int64"), "event_date": s["start"], "previous_status": before["status"].fillna("not_listed"),
        "new_status": s["status"], "event_type": kind, "previous_state_duration": (s["start"] - before["start"]).dt.days.astype("Int64"),
        "duration_is_minimum": before["left_censored"].eq(True).astype(bool), "history_is_partial": ~known,
        "event_provenance": event, "type_provenance": label, "previous_state_provenance": before["provenance"]})
    return out[kind != ""].reset_index(drop=True)[list(PUBLICATION.columns)]


def offline_episodes(catalog: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Every spell offline while active, numbered over the whole horizon. `days` is a lower bound when either end is censored.

    `provenance` says how the gap is known and `restriction_provenance` how its reason is known. They can differ.
    """
    s = _states(catalog[list(CATALOG.columns)])
    s = s[s["status"] == "offline"].copy()
    s["right_censored"] = s["end"].isna()
    s["days"] = (s["end"].fillna(as_of + pd.Timedelta(days=1)) - s["start"]).dt.days
    return s[["sku_id", "episode", "start", "end", "days", "left_censored", "right_censored", "provenance",
              "restriction_category", "restriction_provenance"]].reset_index(drop=True)
