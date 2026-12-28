"""The daily loop. One pass forward in time: no step reads a later day.

Order within a day
  1 calendar and price      5 store customers buy             9 online orders leave a DC, then stores
  2 assortment changes      6 due retries, then online       10 shelf losses
  3 receipts                  customers, meet the catalog    11 store and vendor orders, on sales seen so far
  4 catalog state           7 and available stock            12 returns and disposals after closing
                            8 the rest substitute, go to     13 the day is recorded
                              a store, wait or give up

Demand has its own keyed random streams, so the same customers turn up whatever the catalog or the stock does.
Classes don't interact (substitution stays inside a class), so they can be run in any grouping.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..draws import follow, integers, prefix, uniform
from .config import CAUSES, COUNTS, OUTCOMES, RESERVES, RESPONSES, UNITS, VENDOR_NODE, ControlledConfig
from .plan import FAR, Plan, day_factor, store_keys
from .world import World

RING, VENDOR_RING = 8, 40          # longer than any lead time
SMOOTH = 1 / 28                    # weight of today in the running average of sales
UNLIMITED = 1_000_000              # what a vendor can ship
OUT = {name: i for i, name in enumerate(OUTCOMES)}


@dataclass
class Recorder:
    """Collects the hidden outcomes. The engine works them out either way; without a recorder they are dropped."""
    online: list = field(default_factory=list)       # day, SKU, intended, completed, prevented by cause
    store: list = field(default_factory=list)        # day, SKU, demand, sold
    events: list = field(default_factory=list)       # one row per prevented unit
    resolved: list = field(default_factory=list)     # event id, outcome, day: how deferred units ended


@dataclass
class Batch:
    rows: np.ndarray                 # SKU positions
    inventory: dict                  # column -> SKU x returned day
    store_sales: np.ndarray          # day, SKU, store, units, price type
    online_sales: np.ndarray         # day, SKU, node, units, price type
    assortment: np.ndarray           # SKU, store, day, +1 or -1
    recorder: Recorder | None


def poisson(u: np.ndarray, lam: np.ndarray) -> np.ndarray:
    p = np.exp(-lam)
    c, n = p.copy(), np.zeros(len(u), np.int64)
    for k in range(1, 400):
        more = u >= c
        if not more.any():
            break
        n += more
        p = p * lam / k
        c = np.where(more, c + p, c)
    return n


class _Sum:
    """Adds pair values up to SKUs. Pairs are sorted by SKU, which makes this much cheaper than a grouped count."""

    def __init__(self, pair_sku: np.ndarray, n: int):
        self.n, self.at = n, np.searchsorted(pair_sku, np.arange(n))
        self.some = np.diff(np.r_[self.at, len(pair_sku)]) > 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = x.view(np.int8) if x.dtype == bool else x
        out = np.zeros(self.n, np.float64 if x.dtype.kind == "f" else np.int64)
        if self.some.any():
            out[self.some] = np.add.reduceat(x, self.at[self.some], dtype=np.int16 if x.dtype == np.int8 else x.dtype)
        return out


def _rank(group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position of each item within its group, in arrival order, and the sorting order used."""
    order = np.argsort(group, kind="stable")
    g = group[order]
    head = np.r_[True, g[1:] != g[:-1]] if len(g) else np.zeros(0, bool)
    rank = np.empty(len(g), np.int64)
    rank[order] = np.arange(len(g)) - np.maximum.accumulate(np.where(head, np.arange(len(g)), 0)) if len(g) else 0
    return rank, order


def run_batch(world: World, plan: Plan, cfg: ControlledConfig, rows: np.ndarray, recorder: Recorder | None = None) -> Batch:
    """Simulate the SKUs at these positions, which must be whole classes in product order."""
    p, st, seed = world.products, world.stores, cfg.seed
    sku_id, style, cls = (p[c].to_numpy()[rows] for c in ("sku_id", "style_id", "class_id"))
    vendor, price = p["drop_ship"].to_numpy()[rows], p["list_price"].to_numpy()[rows]
    launch, gone, clear_from = plan.launch[rows], plan.gone[rows], plan.clear_from[rows]
    n, m, days, keep_from = len(rows), len(st), 1 - plan.start, 1 - plan.start - cfg.days
    use = np.flatnonzero(np.isin(plan.pair_sku, rows))
    ps, pm = np.searchsorted(rows, plan.pair_sku[use]), plan.pair_store[use]
    entry, exit_, core, weight, shelf = (x[use] for x in (plan.entry, plan.exit, plan.core, plan.pair_weight, plan.presentation))
    total = _Sum(ps, n)
    lookup = np.full((n, m), -1, np.int64)
    lookup[ps, pm] = np.arange(len(ps))
    opened, closed = ((st[c] - world.as_of).dt.days.fillna(x).astype(np.int64).to_numpy() for c, x in (("open_date", -FAR), ("close_date", FAR)))
    ships, zone = st["ship_from_store"].to_numpy(), (st["dc_zone"] == "West").to_numpy().astype(np.int64)
    store_id, dow0 = st["store_id"].to_numpy(), world.as_of.day_of_week
    lead = integers(2, 6, seed, "store lead time", store_id)[pm]
    vendor_lead, vendor_day = integers(21, 36, seed, "vendor lead time", style), integers(0, 7, seed, "vendor order day", style)
    review, phase = plan.review_days[rows], integers(0, 70, seed, "review phase", style)
    reserve = np.array([cfg.reserve_by_class.get(int(c), cfg.reserve) for c in cls])
    supply = plan.supply[plan.style_row[rows]]
    pair_zone, pair_reserve, pair_ships = zone[pm], reserve[ps], ships[pm]
    in_west = pair_zone.astype(np.int32)
    demand_key, loss_key = store_keys(plan, world, cfg, "store demand", use), store_keys(plan, world, cfg, "shelf loss", use)
    online_key = prefix(seed, "online demand", sku_id)
    c_start, c_end = np.searchsorted(cls, cls, "left"), np.searchsorted(cls, cls, "right")
    head = np.flatnonzero(np.r_[True, style[1:] != style[:-1]])
    which = np.cumsum(np.r_[True, style[1:] != style[:-1]]) - 1
    y_start, y_end = head[which], np.r_[head[1:], n][which]
    chance = {i: np.cumsum([cfg.response[c].get(r, 0) for r in RESPONSES]) for i, c in enumerate(CAUSES)}

    shelfstock, transit, shelf = np.zeros(len(ps), np.int32), np.zeros(len(ps), np.int32), shelf.astype(np.int32)
    ring, vendor_ring = np.zeros((RING, len(ps)), np.int32), np.zeros((VENDOR_RING, n, 2), np.int64)
    dc, assigned = np.zeros((n, 2), np.int64), np.zeros(len(ps), bool)
    sell_until, last_close, last_dc = np.full(len(ps), -FAR), np.zeros(n, np.int64), np.zeros(n, np.int64)
    pace_store, pace_online = plan.planned_store[rows].copy(), plan.planned_online[rows].copy()     # units a day, off season
    waiting: dict[int, list] = {}
    next_id = 0
    inv = {c: np.zeros((n, cfg.days), np.int32) for c in UNITS} | {c: np.zeros((n, cfg.days), np.int16) for c in COUNTS}
    sales, web, moves = [], [], []

    def per(units, at):
        return np.bincount(at, units, n).astype(np.int64)

    def by_zone(units):
        """Pair values up to SKU and the DC that serves the store."""
        west = total(units * in_west)
        return np.stack([total(units) - west, west], 1)

    nothing = np.zeros(n, np.int64)
    fill = prefix(seed, "vendor fill", style)
    weekly = [np.flatnonzero(pm % 7 == d) for d in range(7)]          # one seventh of the stores is counted each day

    for t in range(days):
        off = plan.start + t
        # ---- 1 calendar
        dow = (dow0 + off) % 7
        f_store, f_online = day_factor(plan, cfg, dow, t, rows)
        season = plan.season[plan.profile[rows], t]
        alive = (off >= launch) & (off < gone)
        clear = alive & (off >= clear_from)
        promo = plan.discount[plan.class_row[rows], t] > 0

        # ---- 2 assortment
        before = assigned
        assigned = (off >= entry) & (off < exit_) & (core | plan.in_season[plan.profile[rows], t][ps])
        entering, leaving = assigned & ~before, before & ~assigned
        sell_until[leaving] = off + cfg.sell_through_days
        for change, sign in ((entering, 1), (leaving, -1)):
            i = np.flatnonzero(change)
            if len(i):
                moves.append(np.stack([rows[ps[i]], pm[i], np.full(len(i), off), np.full(len(i), sign)]))

        # ---- 3 receipts. A new product's first delivery comes straight from the vendor on launch day
        def wanted(i, t=t, pace_store=pace_store):
            """For these pairs: shelf minimum plus expected sales, at the pace seen so far and the season ahead."""
            ahead = plan.season[plan.profile[rows], t + 10]
            return shelf[i] + np.ceil((pace_store * ahead * cfg.store_cover_days)[ps[i]] * weight[i]).astype(np.int32)
        due = ring[off % RING].copy()
        ring[off % RING] = 0
        transit -= due
        to_shelf = np.where(assigned, due, 0)
        back_to_dc = by_zone(due - to_shelf)
        diverted = back_to_dc.sum(1)
        dc += back_to_dc
        opening = assigned & ((off == launch) | (t == 0))[ps]
        direct = np.zeros(len(ps), np.int32)
        i = np.flatnonzero(opening)
        direct[i] = wanted(i)
        shelfstock += to_shelf + direct
        vendor_in = vendor_ring[off % VENDOR_RING].copy()
        vendor_ring[off % VENDOR_RING] = 0
        first = alive & ~vendor & ((off == launch) | (t == 0))
        if first.any():
            need = np.ceil(season * 49 * (pace_online + pace_store * total(np.where(assigned, weight, 0.)))).astype(np.int64) + 2
            vendor_in[first] += np.stack([need - need // 2, need // 2], 1)[first]
        dc += vendor_in

        # ---- 4 catalog
        listed = plan.online[rows, t] & ~plan.hold[rows, t]
        limited = plan.restriction[rows, t] >= 0

        # ---- 5 store customers. They only ask for what the store carries, or is selling off
        offered = assigned | (shelfstock > 0)
        stocked = shelfstock > 0
        lam = (plan.store_rate[rows] * f_store)[ps] * weight
        lam = np.where(assigned, lam, lam * cfg.clearance_lift) * offered
        u = follow(demand_key, off)
        i = np.flatnonzero(1 - u <= lam)          # no one else can have a customer, since 1 - exp(-x) <= x
        ask = poisson(u[i], lam[i])
        i, ask = i[ask > 0], ask[ask > 0]
        walk_in = np.zeros(len(ps), np.int32)
        walk_in[i] = np.minimum(ask, shelfstock[i])
        shelfstock -= walk_in
        store_demand = per(ask, ps[i])
        exposure = total(np.where(stocked & assigned, weight, 0.))

        # ---- 6 online customers
        spare = np.where(pair_ships, np.maximum(shelfstock - pair_reserve, 0), 0)
        atp = np.where(vendor, UNLIMITED, dc.sum(1) + total(spare))
        served = np.zeros(n, np.int64)
        back = waiting.pop(off, None)
        if back is not None:                      # retries first: they have waited
            ids, who = (np.concatenate(x) for x in zip(*back, strict=True))
            ok = listed[who] & alive[who] & (_rank(who)[0] < atp[who])
            served += np.bincount(who[ok], minlength=n)
            atp = atp - np.bincount(who[ok], minlength=n)
            if recorder is not None:
                recorder.resolved.append(np.stack([ids, np.where(ok, OUT["recovered"], OUT["lost"]), np.full(len(ids), off)]))
        want = poisson(follow(online_key, off), plan.online_rate[rows] * f_online)
        done = np.where(listed, np.minimum(want, atp), 0)
        served += done
        atp = atp - done
        at_request = atp.copy()                   # what could still have been promised to the customers turned away

        # ---- 7, 8 what happens to the rest. One row per unit, and each ends exactly one way
        short = want - done
        cause = np.where(listed, CAUSES.index("inventory"), np.where(limited, CAUSES.index("restriction"), CAUSES.index("catalog")))
        who = np.repeat(np.arange(n), short)
        to_store = np.zeros(len(ps), np.int32)
        if len(who):
            unit = np.arange(len(who)) - np.repeat(np.cumsum(short) - short, short)
            key = sku_id[who], np.full(len(who), off), unit
            draw, why = uniform(seed, "response", *key), cause[who]
            response = np.empty(len(who), np.int64)
            for c, edges in chance.items():
                response[why == c] = np.minimum(np.searchsorted(edges, draw[why == c], side="right"), len(RESPONSES) - 1)
            outcome, instead, place = np.full(len(who), OUT["lost"]), np.full(len(who), -1), np.full(len(who), -1)
            reduced = np.zeros(len(who), np.int64)       # bought in a store that was selling the item off

            i = np.flatnonzero(response == RESPONSES.index("substitute"))
            if len(i):
                mass = np.r_[0., np.cumsum(plan.online_rate[rows] * (listed & (atp > 0)))]
                w = who[i]
                near = (uniform(seed, "same style", *(k[i] for k in key)) < cfg.same_style_share) & (mass[y_end[w]] > mass[y_start[w]])
                a, b = np.where(near, y_start[w], c_start[w]), np.where(near, y_end[w], c_end[w])
                aim = mass[a] + uniform(seed, "substitute", *(k[i] for k in key)) * (mass[b] - mass[a])
                s = np.clip(np.searchsorted(mass, aim, side="right") - 1, a, b - 1)
                ratio = price[s] / price[w]
                ok = listed[s] & (atp[s] > 0) & (s != w) & (ratio <= cfg.substitute_price_band) & (ratio >= 1 / cfg.substitute_price_band)
                i, s = i[ok], s[ok]
                ok = _rank(s)[0] < atp[s]
                i, s = i[ok], s[ok]
                outcome[i], instead[i] = OUT["substituted"], s
                served += np.bincount(s, minlength=n)
                atp = atp - np.bincount(s, minlength=n)

            i = np.flatnonzero(response == RESPONSES.index("defer"))
            outcome[i] = OUT["unresolved"]
            wait = integers(cfg.defer_days[0], cfg.defer_days[1] + 1, seed, "defer", *(k[i] for k in key))
            for d in np.unique(wait):
                waiting.setdefault(off + int(d), []).append((next_id + i[wait == d], who[i[wait == d]]))

        # ---- 9 online orders leave the fuller DC, then the other, then the stores with most to spare
        left = np.where(vendor, 0, served)
        order = np.argmax(dc, axis=1)
        from_dc = np.zeros((n, 2), np.int64)
        for z in (order, 1 - order):
            take = np.minimum(left, dc[np.arange(n), z])
            from_dc[np.arange(n), z] += take
            left = left - take
        dc -= from_dc
        picked = np.zeros(len(ps), np.int32)
        if left.any():
            i = np.flatnonzero((left[ps] > 0) & (spare > 0))
            i = i[np.lexsort((pm[i], -spare[i], ps[i]))]
            before_me = np.cumsum(spare[i]) - spare[i]
            before_me -= before_me[np.searchsorted(ps[i], ps[i])]
            picked[i] = np.clip(left[ps[i]] - before_me, 0, spare[i])
            shelfstock -= picked

        # ---- 8 continued: a customer who goes to a store finds what is still on the shelf
        if len(who):
            i = np.flatnonzero(response == RESPONSES.index("store"))
            if len(i):
                mass = np.r_[0., np.cumsum(plan.store_weight * ((off >= opened) & (off < closed)))]
                s = np.searchsorted(mass, uniform(seed, "which store", *(k[i] for k in key)) * mass[-1], side="right") - 1
                pair = lookup[who[i], np.minimum(s, m - 1)]
                ok = pair >= 0
                i, pair = i[ok], pair[ok]
                ok = _rank(pair)[0] < shelfstock[pair]
                i, pair = i[ok], pair[ok]
                outcome[i], place[i], reduced[i] = OUT["shifted"], pm[pair], ~assigned[pair]
                to_store = np.bincount(pair, minlength=len(ps)).astype(np.int32)
                shelfstock -= to_store
            if recorder is not None:
                recorder.events.append(np.stack([next_id + np.arange(len(who)), np.full(len(who), off), rows[who], unit, why, np.minimum(at_request[who], UNLIMITED),
                                                 response, outcome, np.where(instead >= 0, rows[np.maximum(instead, 0)], -1), place, reduced]))
            next_id += len(who)

        # ---- 10 shelf losses
        i = weekly[off % 7]
        lost = np.zeros(len(ps), np.int32)
        lost[i] = (shelfstock[i] > 0) & (follow(loss_key[i], off) < 7 * cfg.shrink_rate * shelfstock[i])
        shelfstock -= lost

        # ---- 11 replenishment, from sales seen up to tonight. Nothing is ordered for a store or product on its way out
        sold = walk_in + to_store
        sold_sku = total(sold)
        seen = np.divide(sold_sku, exposure * np.maximum(f_store, 1e-9), out=pace_store.copy(), where=exposure > .02)
        pace_store += np.where(alive, SMOOTH * (seen - pace_store), 0)
        pace_online += np.where(alive & listed, SMOOTH * (served / np.maximum(f_online, 1e-9) - pace_online), 0)
        shipped = np.zeros(len(ps), np.int32)
        turn = np.where(review[ps] == 7, (off + pm) % 7 == 0, (off + phase[ps]) % review[ps] == 0)
        i = np.flatnonzero(assigned & ~clear[ps] & (turn | entering))
        gap = np.maximum(wanted(i) - shelfstock[i] - transit[i], 0)
        i, gap = i[gap > 0], gap[gap > 0]
        if len(i):
            place_id = ps[i] * 2 + pair_zone[i]
            asked = np.bincount(place_id, gap, n * 2)
            ratio = np.minimum(1, dc.ravel() / np.maximum(asked, 1))
            sent = np.floor(gap * ratio[place_id] + 1e-9).astype(np.int32)
            shipped[i] = sent
            dc -= np.bincount(place_id, sent, n * 2).astype(np.int64).reshape(n, 2)
            i = i[sent > 0]
            ring[(off + lead[i]) % RING, i] += shipped[i]
            transit += shipped
        buy = alive & ~clear & ~vendor & ((off + vendor_day) % 7 == 0)
        if buy.any():
            ahead = plan.season[plan.profile[rows], t + vendor_lead]
            reach = total(np.where(assigned, weight, 0.))
            i = np.flatnonzero(assigned & buy[ps])
            empty = per(np.maximum(wanted(i) - shelfstock[i] - transit[i], 0), ps[i])
            goal = ahead * (vendor_lead + 28) * (pace_online + pace_store * reach) + empty
            order_units = np.maximum(np.ceil(goal).astype(np.int64) - dc.sum(1) - vendor_ring.sum((0, 2)), 0)
            order_units = np.ceil(order_units * (cfg.vendor_fill + (1 - cfg.vendor_fill) * follow(fill, off))).astype(np.int64)
            order_units = np.where((off >= supply[:, 0]) & (off < supply[:, 1]), order_units * 3 // 10, order_units)
            west = np.divide(total(np.where(assigned & (pair_zone == 1), weight, 0.)), reach, out=np.full(n, .5), where=reach > 0) * .5 + .25
            i = np.flatnonzero(buy & (order_units > 0))
            q = np.floor(order_units[i] * west[i]).astype(np.int64)
            np.add.at(vendor_ring, ((off + vendor_lead[i]) % VENDOR_RING, i), np.stack([order_units[i] - q, q], 1))

        # ---- 12 after closing: exited stores send back what is left, and ended products are cleared out
        returned = np.where((shelfstock > 0) & ((off + 1 >= closed)[pm] | (~assigned & (off + 1 >= sell_until))) & (off + 1 < gone)[ps], shelfstock, 0)
        shelfstock -= returned
        going = by_zone(returned)
        dc += going
        over = off + 1 == gone
        store_gone = transit_gone = dc_gone = nothing
        if over.any():
            ended = over[ps]
            store_gone, transit_gone, dc_gone = total(shelfstock * ended), total(transit * ended), np.where(over, dc.sum(1), 0)
            shelfstock[ended], transit[ended], ring[:, ended], dc[over], vendor_ring[:, over] = 0, 0, 0, 0, 0

        # ---- 13 records
        close, close_dc = total(shelfstock), dc.sum(1)
        x = t - keep_from
        if x >= 0:
            marked = clear[ps] | ~assigned
            i = np.flatnonzero(sold)
            kind = np.where(marked[i], 2, np.where(promo[ps[i]], 1, 0))
            sales.append(np.stack([np.full(len(i), off), rows[ps[i]], pm[i], sold[i], kind]).astype(np.int32))
            kind = np.where(clear, 2, np.where(promo, 1, 0))
            j = np.flatnonzero(picked)
            nodes = [(np.flatnonzero(from_dc[:, z]), 901 + z, from_dc[:, z]) for z in (0, 1)] + [(np.flatnonzero(vendor & (served > 0)), VENDOR_NODE, served)]
            web.extend(np.stack([np.full(len(i), off), rows[i], np.full(len(i), node), q[i], kind[i]]).astype(np.int32) for i, node, q in nodes)
            web.append(np.stack([np.full(len(j), off), rows[ps[j]], store_id[pm[j]], picked[j], kind[ps[j]]]).astype(np.int32))
            row = {"store_opening_units": last_close, "store_receipts": total(to_shelf), "store_direct_receipts": total(direct), "store_returned_units": going.sum(1),
                   "store_disposed_units": store_gone, "store_lost_units": total(lost), "store_sales_units": sold_sku, "sell_through_units": total(sold * ~assigned),
                   "store_fulfilled_units": total(picked), "store_on_hand_units": close, "clearance_units": total(shelfstock * marked),
                   "in_transit_units": total(transit), "transit_disposed_units": transit_gone, "transit_diverted_units": diverted,
                   "dc_opening_units": last_dc, "dc_receipts": vendor_in.sum(1), "dc_to_store_units": total(shipped), "dc_from_store_units": going.sum(1),
                   "dc_online_units": from_dc.sum(1), "vendor_online_units": np.where(vendor, served, 0), "dc_disposed_units": dc_gone, "dc_on_hand_units": close_dc,
                   "stores_open": np.full(n, ((off >= opened) & (off < closed)).sum()), "stores_assigned": total(assigned),
                   "stores_carrying": total(assigned | (shelfstock > 0)), "stores_stocked": total(shelfstock > 0),
                   "stores_selling": total(sold > 0),
                   "available_to_promise": close_dc + total(np.where(pair_ships, np.maximum(shelfstock - pair_reserve, 0), 0))}
            for k in RESERVES[1:]:
                over_k = np.maximum(shelfstock - k, 0)
                row[f"available_r{k}"], row[f"stores_above_r{k}"] = total(over_k), total(over_k > 0)
            for c, v in row.items():
                inv[c][:, x] = v
        if recorder is not None:
            i = np.flatnonzero(want)
            blocked = [np.where(cause[i] == c, short[i], 0) for c in range(len(CAUSES))]
            recorder.online.append(np.stack([np.full(len(i), off), rows[i], want[i], done[i], *blocked]).astype(np.int32))
            i = np.flatnonzero(store_demand)
            recorder.store.append(np.stack([np.full(len(i), off), rows[i], store_demand[i], total(walk_in)[i]]).astype(np.int32))
        last_close, last_dc = close, close_dc

    def join(parts, height):
        return np.concatenate(parts, axis=1) if parts else np.zeros((height, 0), np.int32)
    return Batch(rows, inv, join(sales, 5), join(web, 5), join(moves, 4), recorder)
