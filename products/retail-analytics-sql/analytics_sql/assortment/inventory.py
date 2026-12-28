"""Contract A: a stock history rebuilt around what is known (every unit consumed, and today's snapshot).

Each unit is a lot with a receipt day and an end day. Observed consumption and today's stock fix the end days; only the
receipt days are simulated. Stock is the number of open lots, so it balances and can't go negative, and today's
total equals the snapshot without a balancing adjustment. Because a lot's receipt day is drawn backward from its end,
the history knows the future: it is a synthetic reconstruction, not point-in-time data.

Days are counted from the as-of date (0), so earlier days are negative. SKUs are independent once a few totals are
known, so they are built in batches and the batch size changes memory, not results.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contracts import HORIZON, INVENTORY, PATTERNS, RESERVES, AssortmentConfig
from .draws import exponential, integers, uniform
from .source import Sources

OPEN = 1            # exclusive end of anything still running on the as-of date
FAR = -100_000
RECENT = 56         # days used to measure how fast stock turns
BATCH = 100         # SKUs built at a time; larger batches use more memory and are no faster
SEASON_END = {"summer": (9, 30), "spring": (6, 30), "winter": (2, 28), "holiday": (1, 15), "bts": (9, 30)}
DC_OF_ZONE = {"East": 901, "West": 902}
KINDS = {"sale": 0, "fulfilled": 1, "dc_online": 2}


@dataclass(frozen=True)
class Ranging:
    """When each SKU is ranged in each store, as day offsets [entry, exit). A store may sell its last units on the exit day."""
    method: str                    # the ranging method used
    pattern: np.ndarray            # per SKU: the pattern proposed for its style
    outcome: np.ndarray            # per SKU: not proposed, compatible or contradicted (by a sale)
    home_region: np.ndarray        # per SKU, used by regional_rollout
    entry: np.ndarray              # SKU x store
    exit: np.ndarray
    listed: np.ndarray             # SKU x store: has a row in today's snapshot
    inferred: np.ndarray           # SKU x store: could have a row today but has none, and is ranged only because it sold
    silent_sales: np.ndarray       # per SKU: sales its usual pace would have made in the store-days the pattern removes
    contradicting_units: np.ndarray   # per SKU: units sold on those store-days

    def covers(self, sku, store, day) -> np.ndarray:
        a, b = self.entry[sku, store], self.exit[sku, store]
        return (day >= a) & (day <= b) & (a < b)


def offsets(dates: pd.Series, as_of: pd.Timestamp, missing: int) -> np.ndarray:
    return (dates - as_of).dt.days.fillna(missing).astype(np.int64).to_numpy()


def store_lines(src: Sources) -> tuple[np.ndarray, ...]:
    """Store consumption as SKU position, store position, day offset and units."""
    c = src.consumption[src.consumption["kind"] != "dc_online"]
    return (np.searchsorted(src.products["sku_id"], c["sku_id"]), np.searchsorted(src.stores["store_id"], c["location_id"]),
            offsets(c["day"], src.as_of, FAR), c["units"].to_numpy())


def build_ranging(src: Sources, cfg: AssortmentConfig) -> Ranging:
    """Which stores carried each SKU, and when.

    Today is the snapshot's rows. Before that, the "evidence" method starts from every store that has a row or a recorded
    sale. A store that sold the SKU but has no row today carried it until its last sale. A pattern is applied to a SKU
    only if none of its sales contradicts it. The "pattern" method applies every pattern and lets sales contradict it.
    """
    p, st, seed = src.products, src.stores, cfg.seed
    n, m = len(p), len(st)
    sku_id, style, store_id = p["sku_id"].to_numpy(), p["style_id"].to_numpy(), st["store_id"].to_numpy()
    vendor = p["drop_ship"].to_numpy()[:, None]
    names = [x for x in PATTERNS if cfg.pattern_shares.get(x, 0) > 0]
    share = np.cumsum([cfg.pattern_shares[x] for x in names])
    pattern = np.array(names, object)[np.minimum(np.searchsorted(share, uniform(seed, "pattern", style), side="right"), len(names) - 1)]
    seasonal = p["season_profile"].isin(list(SEASON_END)).to_numpy() & (uniform(seed, "seasonal", style) < .5)
    pattern[seasonal & (pattern == "stable")] = "seasonal"
    regions = np.unique(st["region"].to_numpy())
    home = regions[integers(0, len(regions), seed, "home region", style)]
    rollout = -integers(60, 500, seed, "rollout", style)[:, None]
    pair = sku_id[:, None], store_id[None, :]
    u_carry, u_pick = uniform(seed, "carried", *pair), uniform(seed, "changed store", *pair)
    lag, when = integers(0, 45, seed, "rollout lag", *pair), integers(14, 700, seed, "change day", *pair)

    base = np.maximum(offsets(p["launch_date"], src.as_of, FAR)[:, None], offsets(st["open_date"], src.as_of, FAR)[None, :])
    end = np.minimum(offsets(p["discontinue_date"], src.as_of, OPEN)[:, None], offsets(st["close_date"], src.as_of, OPEN)[None, :])
    end = np.minimum(end, OPEN)
    snap = src.snapshot[~src.snapshot["is_dc"]]
    row = np.zeros((n, m), bool)
    row[np.searchsorted(sku_id, snap["sku_id"]), np.searchsorted(store_id, snap["location_id"])] = True
    alive = end == OPEN
    # Discontinued SKUs and closed stores can't have a row, so some are drawn at the rate each store shows today.
    live = alive & ~vendor
    rate = row.sum(0) / np.maximum(live.sum(0), 1)
    rate = np.where(live.any(0), rate, rate[live.any(0)].mean() if live.any() else 0)
    drawn = np.where(alive, row, (u_carry < rate[None, :]) & ~vendor)

    s, l_, d, units = store_lines(src)
    first, last = np.full((n, m), OPEN), np.full((n, m), FAR)
    np.minimum.at(first, (s, l_), d)
    np.maximum.at(last, (s, l_), d)
    sold = (last > FAR) & ~vendor
    inferred = sold & alive & ~row

    # What each pattern would change: a later entry, or an exit from a store that has no row today.
    grow = (pattern == "expanding")[:, None] & (u_pick < .6)
    abroad = (pattern == "regional_rollout")[:, None] & (st["region"].to_numpy()[None, :] != home[:, None])
    late = np.where(grow, -when, np.where(abroad, rollout + lag, FAR))
    left = live & ~row & (u_pick < .8)
    season = p["season_profile"].map(lambda x: _season_end(x, src.as_of)).to_numpy()[:, None]
    early = np.where((pattern == "contracting")[:, None] & left, -when, np.where((pattern == "seasonal")[:, None] & left, season, OPEN))

    if cfg.ranging_method == "pattern":
        ranged, exit_ = drawn, np.where(drawn, end, FAR)
    else:
        ranged = drawn | sold
        exit_ = np.where(inferred, last, np.where(ranged, end, FAR))
    late = np.where(ranged & (late > np.maximum(base, 1 - HORIZON)) & (late < end), late, FAR)
    early = np.where((early < OPEN) & (early > base), early, OPEN)
    moved = (late > FAR) | (early < OPEN)
    hit = moved[s, l_] & ~vendor[s, 0] & ((d < late[s, l_]) | (d > early[s, l_]))
    against = np.bincount(s[hit], units[hit], n).astype(np.int64)
    outcome = np.where(~moved.any(1), "not proposed", np.where(against > 0, "contradicted", "compatible")).astype(object)

    # How many sales its usual pace would have made in the store-days the pattern says it was absent from.
    floor = np.maximum(base, 1 - HORIZON)
    days = np.where(ranged, np.maximum(np.minimum(exit_, OPEN) - floor, 0), 0)
    inside = (d > -HORIZON) & ~vendor[s, 0]
    size = np.bincount(l_[inside], minlength=m) / np.maximum(days.sum(0), 1)     # a small store is silent for longer
    pace = np.bincount(s[inside], minlength=n) / np.maximum((days * size).sum(1), 1e-9)
    gone = np.where(late > FAR, np.maximum(late - floor, 0), 0) + np.where(early < OPEN, OPEN - np.maximum(early, floor), 0)

    use = np.full(n, True) if cfg.ranging_method == "pattern" else outcome == "compatible"
    entry = np.where(use[:, None], np.maximum(base, late), base)
    exit_ = np.where(use[:, None] & (early < OPEN), early, exit_)
    return Ranging(cfg.ranging_method, pattern, outcome, home, entry, np.maximum(exit_, entry), row,
                   inferred & (exit_ > entry) & (cfg.ranging_method == "evidence"), pace * (gone * size).sum(1), against)


def _season_end(profile: str, as_of: pd.Timestamp) -> int:
    if profile not in SEASON_END:
        return FAR
    end = pd.Timestamp(as_of.year, *SEASON_END[profile])
    return ((end if end < as_of else end - pd.DateOffset(years=1)) - as_of).days


def _residence(stock: np.ndarray, recent: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Average days a unit is held = stock / units leaving per day (Little's law), steadied toward the class average."""
    flow = recent / RECENT
    by_stock, by_flow = np.bincount(group, stock), np.bincount(group, flow)
    prior = np.divide(by_stock, by_flow, out=np.full(len(by_stock), 60.), where=by_flow > 0)[group]
    pull = 5 / RECENT
    return np.clip((stock + pull * prior) / (flow + pull), 3, 240)


def _received(end: np.ndarray, hold: np.ndarray, draw: np.ndarray, cadence: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """A receipt day on the replenishment calendar, on average `hold` days before the lot ends and at least one day before."""
    raw = end - np.floor(draw * np.maximum(hold - (cadence - 1) / 2, 1)).astype(np.int64)
    raw = raw - (raw - phase) % cadence
    return np.where(raw == end, raw - cadence, raw)


class _Grid:
    """SKU x day totals over the working window, built from signed changes."""

    def __init__(self, n_sku: int, start: int):
        self.n, self.start, self.width = n_sku, start, 1 - start

    def add(self, sku, day, weight=None) -> np.ndarray:
        """Totals by SKU and day. Days before the window fall on its first column, days after it are dropped."""
        keep = day <= 0
        at = sku[keep] * self.width + np.maximum(day[keep], self.start) - self.start
        w = None if weight is None else weight[keep]
        return np.bincount(at, w, self.n * self.width).reshape(self.n, self.width).astype(np.int32)

    def running(self, sku, day, weight) -> np.ndarray:
        return np.cumsum(self.add(sku, day, weight), axis=1, dtype=np.int32)


def _levels(grid: _Grid, sku, loc, recv, end, n_loc: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """For each reserve k: units above k and locations above k, taken location by location before adding up."""
    recv = np.maximum(recv, grid.start)
    keep = end > recv     # lots received and consumed on one day never appear in closing stock
    sku, loc, recv, end = sku[keep], loc[keep], recv[keep], end[keep]
    width = grid.width + 1
    key = np.concatenate([(sku * n_loc + loc) * width + recv - grid.start, (sku * n_loc + loc) * width + np.minimum(end, OPEN) - grid.start])
    key, where = np.unique(key, return_inverse=True)
    change = np.bincount(where, np.repeat([1, -1], len(sku)), len(key)).astype(np.int64)
    after = np.cumsum(change)     # every lot closes, so each SKU-location starts again from zero
    before = after - change
    s, d = key // width // n_loc, key % width + grid.start
    out = {}
    for k in RESERVES:
        units = np.maximum(after - k, 0) - np.maximum(before - k, 0)
        places = (after > k).astype(np.int64) - (before > k)
        out[k] = grid.running(s, d, units), grid.running(s, d, places)
    return out


def _dtype(column: str):
    kind = INVENTORY.columns[column]
    if column == "sku_id" or kind == "date":
        return np.int64
    return bool if kind == "bool" else np.int16 if column.startswith("stores_") else np.int32


def _nth(units: np.ndarray) -> np.ndarray:
    """0, 1, 2... within each line, once every line is repeated by its units."""
    return np.arange(units.sum()) - np.repeat(np.cumsum(units) - units, units)


class _Builder:
    """The totals that need every SKU, then one batch of SKUs at a time."""

    def __init__(self, src: Sources, cfg: AssortmentConfig, ranging: Ranging):
        self.src, self.cfg, self.ranging = src, cfg, ranging
        p, c = src.products, src.consumption
        self.sku_id = p["sku_id"].to_numpy()
        self.first = 1 - cfg.days
        self.start = min(self.first - cfg.clearance_days, -62)
        n = len(p)
        group = np.unique(p["class_id"], return_inverse=True)[1]
        day = offsets(c["day"], src.as_of, FAR)
        sku = np.searchsorted(self.sku_id, c["sku_id"])
        order = np.argsort(sku, kind="stable")
        order = order[day[order] >= self.start]
        self.sku, self.day = sku[order], day[order]
        self.location, self.units = c["location_id"].to_numpy()[order], c["units"].to_numpy()[order]
        self.marked = c["clearance_units"].to_numpy()[order].astype(np.int64)
        self.kind = c["kind"].map(KINDS).to_numpy()[order].astype(np.int64)
        self.vendor = p["drop_ship"].to_numpy()
        self.life = offsets(p["launch_date"], src.as_of, FAR), np.minimum(offsets(p["discontinue_date"], src.as_of, OPEN), OPEN)

        in_store, new = self.kind != KINDS["dc_online"], self.day > -RECENT
        ranged = np.zeros(len(order), bool)
        store = np.searchsorted(src.stores["store_id"], self.location[in_store])
        ranged[in_store] = ranging.covers(self.sku[in_store], store, self.day[in_store])
        snap = src.snapshot[src.snapshot["units"] > 0]
        self.held = {dc: (np.searchsorted(self.sku_id, x["sku_id"]), x["location_id"].to_numpy(), x["units"].to_numpy())
                     for dc, x in ((dc, snap[snap["is_dc"] == dc].sort_values(["sku_id", "location_id"])) for dc in (False, True))}

        def hold(dc, use):
            return _residence(np.bincount(self.held[dc][0], self.held[dc][2], n), np.bincount(self.sku[use], self.units[use], n), group)
        self.hold = hold(False, ranged & new)
        self.dc_hold = hold(True, new & ~(in_store & self.vendor[self.sku]))     # units that draw on distribution centers

        cadence = np.array([7, 14, 28])[np.searchsorted([.4, .8], uniform(cfg.seed, "cadence", self.sku_id), side="right")]
        self.cadence = np.where(uniform(cfg.seed, "intermittent", self.sku_id) < cfg.intermittent_share, 56, cadence)

    def rows(self) -> np.ndarray:
        """Days returned for each SKU: from launch to the day before discontinuation, inside the window."""
        return np.maximum(self.life[1] - np.maximum(self.life[0], self.first), 0)

    def batch(self, lo: int, hi: int) -> dict[str, np.ndarray]:
        src, cfg, seed, start = self.src, self.cfg, self.cfg.seed, self.start
        st, n = src.stores, hi - lo
        store_id, m = st["store_id"].to_numpy(), len(st)
        entry, exit_, inferred = (x[lo:hi] for x in (self.ranging.entry, self.ranging.exit, self.ranging.inferred))
        ids, vendor, cadence = self.sku_id[lo:hi], self.vendor[lo:hi], self.cadence[lo:hi]
        life = self.life[0][lo:hi], self.life[1][lo:hi]
        grid = _Grid(n, start)
        phase = integers(0, 56, seed, "phase", ids[:, None], store_id[None, :])
        a, b = np.searchsorted(self.sku, [lo, hi])
        sku, day, units, kind, marked = self.sku[a:b] - lo, self.day[a:b], self.units[a:b], self.kind[a:b], self.marked[a:b]
        location, in_store = self.location[a:b], kind != KINDS["dc_online"]

        def held(dc):
            s, where, count = self.held[dc]
            x = slice(*np.searchsorted(s, [lo, hi]))
            return np.repeat(s[x] - lo, count[x]), np.repeat(where[x], count[x]), _nth(count[x])

        # ---- stores: one lot per unit consumed, per unit on hand today and per unit lost
        cs, cd, cu, ck = sku[in_store], day[in_store], units[in_store], kind[in_store]
        s1, d1, k1, l1 = (np.repeat(x, cu) for x in (cs, cd, ck, np.searchsorted(store_id, location[in_store])))
        key = ids[s1], store_id[l1], d1, k1, _nth(cu)
        ranged = (d1 >= entry[s1, l1]) & (d1 <= exit_[s1, l1]) & (entry[s1, l1] < exit_[s1, l1])
        s2, where, nth = held(False)
        l2 = np.searchsorted(store_id, where)
        # A loss is dated on a day the SKU moved in that store; dating it earlier would leave too few losses near today.
        lost = np.flatnonzero((uniform(seed, "lost", *key) < cfg.shrink_rate) & ranged)
        s3, l3, d3 = s1[lost], l1[lost], d1[lost]
        s, l_, end = np.concatenate([s1, s2, s3]), np.concatenate([l1, l2, l3]), np.concatenate([d1, np.full(len(s2), OPEN), d3])
        draw = np.concatenate([exponential(seed, "held before sale", *key), exponential(seed, "held today", ids[s2], where, nth),
                               exponential(seed, "held before loss", *(x[lost] for x in key))])
        recv = np.maximum(_received(np.minimum(end, 0), self.hold[lo:hi][s], draw, cadence[s], phase[s, l_]), entry[s, l_])
        recv[:len(s1)] = np.where(ranged, recv[:len(s1)], d1)     # sold where it was not ranged: in and out the same day
        store = _levels(grid, s, l_, recv, end, m)
        arrived = recv >= start

        sale, picked = ck == KINDS["sale"], ck == KINDS["fulfilled"]
        out = {"store_receipts": grid.add(s[arrived], recv[arrived]), "store_adjustments": -grid.add(s3, d3),
               "store_sales_units": grid.add(cs[sale], cd[sale], cu[sale]),
               "store_fulfilled_units": grid.add(cs[picked], cd[picked], cu[picked]),
               "store_on_hand_units": store[0][0], "pass_through_units": grid.add(s1[~ranged], d1[~ranged])}
        out["vendor_direct_units"] = np.where(vendor[:, None], out["pass_through_units"], 0)

        # ---- clearance: only what had been sold by that day
        out["clearance_sales_units"] = grid.add(sku, day, marked)
        trailing = [np.cumsum(out[x], axis=1, dtype=np.int64) for x in ("clearance_sales_units", "store_sales_units")]
        for x in trailing:
            x[:, cfg.clearance_days:] -= x[:, :-cfg.clearance_days].copy()
        out["clearance_known"] = trailing[1] > 0
        out["clearance_units"] = out["store_on_hand_units"] * trailing[0] // np.maximum(trailing[1], 1)

        # ---- counts of stores
        opened, closed = offsets(st["open_date"], src.as_of, FAR), offsets(st["close_date"], src.as_of, OPEN)
        axis = np.arange(start, 1)
        trading = ((axis[None, :] >= opened[:, None]) & (axis[None, :] < closed[:, None])).sum(0)
        out["stores_open"] = np.broadcast_to(trading, (n, grid.width))
        for name, which in (("stores_carrying", exit_ > entry), ("stores_carrying_inferred", inferred)):
            i, j = np.nonzero(which)
            out[name] = grid.running(np.concatenate([i, i]), np.concatenate([entry[i, j], exit_[i, j]]), np.repeat([1, -1], len(i)))
        out["stores_stocked"] = store[0][1]
        out["available_units"], out["stores_above_reserve"] = store[cfg.reserve]
        for k in RESERVES[1:]:
            out[f"available_r{k}"], out[f"stores_above_r{k}"] = store[k]

        # ---- distribution centers: what stores received plus what was shipped to online customers
        sent, online = arrived & ~vendor[s], ~in_store           # vendors supply the stores that sell their items
        zone = st["dc_zone"].map(DC_OF_ZONE).to_numpy()
        xs = np.concatenate([s[sent], np.repeat(sku[online], units[online])])
        xl = np.concatenate([zone[l_[sent]], np.repeat(location[online], units[online])])
        xd = np.concatenate([recv[sent], np.repeat(day[online], units[online])])
        order = np.lexsort((xd, xl, xs))
        xs, xl, xd = xs[order], xl[order], xd[order]
        new = np.ones(len(xs), bool)
        new[1:] = (xs[1:] != xs[:-1]) | (xl[1:] != xl[:-1]) | (xd[1:] != xd[:-1])
        nth_x = np.arange(len(xs)) - np.maximum.accumulate(np.where(new, np.arange(len(xs)), 0))
        hs, hl, nth = held(True)
        ds, dl, dend = np.concatenate([xs, hs]), np.concatenate([xl, hl]), np.concatenate([xd, np.full(len(hs), OPEN)])
        ddraw = np.concatenate([exponential(seed, "held in DC", ids[xs], xl, xd, nth_x), exponential(seed, "held in DC today", ids[hs], hl, nth)])
        drecv = _received(np.minimum(dend, 0), self.dc_hold[lo:hi][ds], ddraw, np.where(cadence == 56, 56, 14)[ds], phase[ds, 0])
        drecv = np.maximum(drecv, life[0][ds])
        dc = _levels(grid, ds, dl - DC_OF_ZONE["East"], drecv, dend, len(DC_OF_ZONE))
        out["dc_receipts"] = grid.add(ds[drecv >= start], drecv[drecv >= start])
        out["dc_to_store_units"] = grid.add(s[sent], recv[sent])
        out["dc_online_units"] = grid.add(sku[online], day[online], units[online])
        out["dc_on_hand_units"] = dc[0][0]
        for echelon in ("store", "dc"):
            out[f"{echelon}_opening_units"] = np.pad(out[f"{echelon}_on_hand_units"], ((0, 0), (1, 0)))[:, :-1]

        # ---- one row per SKU and day it could be sold
        keep = (axis[None, :] >= np.maximum(life[0], self.first)[:, None]) & (axis[None, :] < life[1][:, None])
        i, j = np.nonzero(keep)
        dates = (src.as_of.as_unit("ns") + pd.to_timedelta(axis, unit="D")).as_unit("ns").asi8
        return {"business_date": dates[j], "sku_id": ids[i]} | {c: out[c][keep] for c in INVENTORY.columns if c in out}


def _frame(columns: dict[str, np.ndarray]) -> pd.DataFrame:
    columns = {c: v.view("datetime64[ns]") if INVENTORY.columns[c] == "date" else v for c, v in columns.items()}
    return pd.DataFrame(columns, copy=False)


def inventory_batches(src: Sources, cfg: AssortmentConfig, ranging: Ranging, batch_size: int = BATCH) -> Iterator[pd.DataFrame]:
    """The same rows as `build_inventory`, a few SKUs at a time, for callers that don't need all of them in memory."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    b = _Builder(src, cfg, ranging)
    for lo in range(0, len(b.sku_id), batch_size):
        got = b.batch(lo, min(lo + batch_size, len(b.sku_id)))
        yield _frame({c: got[c].astype(_dtype(c), copy=False) for c in INVENTORY.columns})


def build_inventory(src: Sources, cfg: AssortmentConfig, ranging: Ranging, batch_size: int = BATCH) -> pd.DataFrame:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    b = _Builder(src, cfg, ranging)
    out = {c: np.empty(b.rows().sum(), _dtype(c)) for c in INVENTORY.columns}     # filled in place, so no copy is joined
    at = 0
    for lo in range(0, len(b.sku_id), batch_size):
        got = b.batch(lo, min(lo + batch_size, len(b.sku_id)))
        size = len(got["sku_id"])
        for c, v in out.items():
            v[at:at + size] = got[c]
        at += size
    return _frame(out)
