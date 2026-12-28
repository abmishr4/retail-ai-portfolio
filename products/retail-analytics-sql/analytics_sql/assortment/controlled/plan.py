"""Decisions taken before a day's trading: what sells where, what is published when, and how much customers would like it.

Everything here is drawn without looking at a sale, because no sale exists yet. The engine reads a plan one day at a time.
The plan also holds the hidden causes (patterns, demand rates, reasons for gaps); observable output never does.

Days are counted from the as-of date (0). Arrays with a day axis start on the first warm-up day.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..draws import integers, normal, prefix, uniform
from .config import PATTERNS, RESTRICTIONS, STAGES, WORK, ControlledConfig
from .world import World

FAR = 100_000
# (first month, day, last month, day): when a seasonal item is ranged beyond its core stores.
SEASONS = {"spring": (2, 15, 6, 15), "summer": (4, 1, 9, 15), "winter": (9, 15, 2, 28), "holiday": (10, 15, 1, 5), "bts": (7, 1, 9, 30), "flat": None}
# (day of year of the peak, width in days, height) of demand.
PEAKS = {"spring": (105, 35, 1.2), "summer": (182, 45, 1.5), "winter": (354, 50, 1.6), "holiday": (344, 20, 4.), "bts": (232, 20, 2.), "flat": (346, 14, .6)}
DOW_STORE = np.array([.80, .80, .85, .90, 1.15, 1.45, 1.05])     # Monday first
DOW_ONLINE = np.array([1.10, 1.05, 1.0, 1.0, .95, .90, 1.0])
GAP_CAUSES = ("", "launch lag", "content", "photography", "ready but unpublished", "unexplained delay", "variant published late", "backlog",
              "temporary", "recurring", "unexplained interruption", "partial interruption", "purchase hold", "store only", "clearance")
CAUSE = {name: i for i, name in enumerate(GAP_CAUSES)}
STAGE = {name: i for i, name in enumerate(STAGES)}
AHEAD = 60          # days of calendar kept past the as-of date, for looking up the season


@dataclass(frozen=True)
class Plan:
    start: int                    # offset of the first simulated day
    launch: np.ndarray            # SKU: first day on sale
    gone: np.ndarray              # SKU: first day no longer on sale
    clear_from: np.ndarray        # SKU: first day at clearance prices
    # ---- store assortment, one row per SKU and store that is ever planned; sorted by SKU
    pair_sku: np.ndarray
    pair_store: np.ndarray
    entry: np.ndarray             # [entry, exit)
    exit: np.ndarray
    core: np.ndarray              # false: carried only in season
    presentation: np.ndarray      # units a store wants on the shelf whatever the sales
    # ---- calendar
    season: np.ndarray            # profile x day, demand
    in_season: np.ndarray         # profile x day, ranging
    profile: np.ndarray           # SKU
    discount: np.ndarray          # SKU's class x day
    class_row: np.ndarray         # SKU -> row of discount
    # ---- catalog, SKU x day
    active: np.ndarray
    online: np.ndarray            # published
    hold: np.ndarray              # published but not purchasable
    restriction: np.ndarray       # index into RESTRICTIONS, -1 for none
    stage: np.ndarray             # index into STAGES, -1 for none
    # ---- hidden: demand and labels
    store_rate: np.ndarray        # SKU: units a day over the whole chain
    online_rate: np.ndarray
    pair_weight: np.ndarray       # share of the chain's store demand that this store sees, with regional taste
    store_weight: np.ndarray      # store: share of the chain's customers
    growth: np.ndarray            # style x day multiplier
    wobble: np.ndarray            # style x week multiplier
    style_row: np.ndarray         # SKU -> row of growth and wobble
    planned_store: np.ndarray     # what the buyers expect, which is not what customers want
    planned_online: np.ndarray
    review_days: np.ndarray       # SKU: days between store replenishment reviews
    supply: np.ndarray            # style x 2: first and last day of short deliveries
    pattern: np.ndarray           # SKU, index into PATTERNS
    cause: np.ndarray             # SKU x day, index into GAP_CAUSES
    gaps: pd.DataFrame            # one row per planned gap of a style

    def without_gaps(self, skus: np.ndarray) -> Plan:
        """The same world, except that these SKUs (positions) are always published and purchasable while on sale."""
        online, hold, restriction = self.online.copy(), self.hold.copy(), self.restriction.copy()
        online[skus], hold[skus], restriction[skus] = self.active[skus], False, -1
        return replace(self, online=online, hold=hold, restriction=restriction)


def _offsets(dates: pd.Series, as_of: pd.Timestamp, missing: int) -> np.ndarray:
    return (dates - as_of).dt.days.fillna(missing).astype(np.int64).to_numpy()


def calendar(world: World, start: int, until: int = AHEAD) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Dates, the demand curve and the ranging season of every profile. Known in advance to everybody."""
    dates = pd.date_range(world.as_of + pd.Timedelta(days=start), world.as_of + pd.Timedelta(days=until), freq="D")
    doy, md = dates.day_of_year.to_numpy(), dates.month.to_numpy() * 100 + dates.day.to_numpy()
    curve, ranged = np.ones((len(PEAKS), len(dates))), np.ones((len(PEAKS), len(dates)), bool)
    for i, name in enumerate(PEAKS):
        peak, width, height = PEAKS[name]
        away = np.abs(doy - peak)
        away = np.minimum(away, 365 - away)
        curve[i] = (.7 if name != "flat" else .95) + height * np.exp(-.5 * (away / width) ** 2)
        if SEASONS[name]:
            a, b = SEASONS[name][0] * 100 + SEASONS[name][1], SEASONS[name][2] * 100 + SEASONS[name][3]
            ranged[i] = (md >= a) & (md <= b) if a <= b else (md >= a) | (md <= b)
    return dates, curve, ranged


def build_plan(world: World, cfg: ControlledConfig) -> Plan:
    p, seed = world.products, cfg.seed
    start = 1 - cfg.horizon - cfg.warmup
    sku, style, cls = (p[c].to_numpy() for c in ("sku_id", "style_id", "class_id"))
    first = np.flatnonzero(np.r_[True, style[1:] != style[:-1]])       # products come in class, style and SKU order
    row = np.cumsum(np.r_[True, style[1:] != style[:-1]]) - 1          # SKU -> style position
    s_id, size = style[first], np.diff(np.r_[first, len(p)])
    launch, gone = _offsets(p["launch_date"], world.as_of, FAR), _offsets(p["discontinue_date"], world.as_of, FAR)
    # Products with no end date yet still have one planned, so that some are on their way out today.
    gone = np.where(gone == FAR, integers(1, 2000, seed, "end of life", style), gone)
    clear_from = np.maximum(gone - integers(28, 71, seed, "clearance", style), launch)
    dates, season, in_season = calendar(world, start)
    names = list(PEAKS)
    profile = p["season_profile"].map({x: i for i, x in enumerate(names)}).to_numpy()

    demand = _demand(world, cfg, style, cls, sku, row, s_id, start)
    affinity = demand.pop("affinity")
    pairs = _assortment(world, cfg, s_id, row, size, launch, gone, profile[first], affinity)
    planned = {f"planned_{k}": demand[f"{k}_rate"] * np.exp(.5 * normal(seed, f"buyers' error {k}", sku)) for k in ("store", "online")}

    classes, class_row = np.unique(cls, return_inverse=True)
    discount = np.zeros((len(classes), len(dates)), np.float32)
    names = {s: p.drop_duplicates("class_id").sort_values("class_id")[f"{s.lower()}_name"].to_numpy() for s in ("CLASS", "DEPARTMENT", "DIVISION")}
    for x in world.promotions.itertuples():
        hit = np.ones(len(classes), bool) if x.scope == "ALL" else names[x.scope] == x.scope_value
        a, b = (max((d - world.as_of).days - start, 0) for d in (x.start_date, x.end_date + pd.Timedelta(days=1)))
        discount[hit, a:b] = np.maximum(discount[hit, a:b], x.discount_pct)

    cut = uniform(seed, "short supply", s_id) < cfg.supply_cut_share
    begin = -integers(0, 730, seed, "short supply from", s_id)
    supply = np.where(cut[:, None], np.stack([begin, begin + 120], 1), FAR)
    return Plan(start=start, launch=launch, gone=gone, clear_from=clear_from, season=season, in_season=in_season, profile=profile, discount=discount,
                class_row=class_row, style_row=row, supply=supply, **pairs, **demand, **planned,
                **_catalog(cfg, s_id, first, size, sku, start, launch, gone, clear_from))


def _demand(world, cfg, style, cls, sku, row, s_id, start) -> dict:
    """Popularity, channel and regional taste. Channel taste is drawn apart from popularity, so every combination occurs."""
    p, st, seed = world.products, world.stores, cfg.seed
    regions, store_region = np.unique(st["region"], return_inverse=True)
    affinity = np.exp(.35 * normal(seed, "regional taste", s_id[:, None], np.arange(len(regions))))
    size = st["size_tier"].map({"small": .6, "medium": 1., "large": 1.7}).to_numpy() * np.exp(.25 * normal(seed, "store trade", st["store_id"]))
    place = p.groupby(["style_id", "color"]).cumcount().to_numpy()       # middle sizes sell more than the ends of a run
    run = p.groupby(["style_id", "color"])["sku_id"].transform("size").to_numpy()
    middle = np.where(run > 2, 1.35 - .9 * np.abs((place + .5) / run - .5) * 2, 1.)
    total = cfg.demand_scale * middle * np.exp(.4 * normal(seed, "class demand", cls) + cfg.style_spread * normal(seed, "style demand", style)
                                               - cfg.style_spread ** 2 / 2 + .3 * normal(seed, "SKU demand", sku))
    total *= (p["list_price"].to_numpy() / 40) ** -.4                    # dearer items sell fewer units
    total *= np.where(uniform(seed, "sparse", style) < cfg.sparse_share, .1, 1)
    odds = np.log(.4 / .6) + .5 * normal(seed, "class channel", cls) + cfg.channel_spread * normal(seed, "style channel", style) + .2 * normal(seed, "SKU channel", sku)
    online = 1 / (1 + np.exp(-odds))
    days = np.arange(start, 1)
    turn = -integers(30, 600, seed, "emerging from", s_id)
    ramp = .2 + 1.8 / (1 + np.exp(-(days[None, :] - turn[:, None]) / 30))
    growth = np.where((uniform(seed, "emerging", s_id) < cfg.emerging_share)[:, None], ramp, 1).astype(np.float32)
    weeks = np.arange(start // 7, 1)
    wobble = np.exp(.25 * normal(seed, "week", s_id[:, None], weeks)).astype(np.float32)
    return {"store_rate": total * (1 - online), "online_rate": total * online, "store_weight": size / size.sum(), "growth": growth, "wobble": wobble,
            "affinity": affinity[:, store_region]}


def _assortment(world, cfg, s_id, row, size, launch, gone, profile, affinity) -> dict:
    """Which stores are meant to carry each style, and when. Buyers know regional taste; they don't know sales."""
    st, seed = world.stores, cfg.seed
    first = np.searchsorted(row, np.arange(len(s_id)))
    store = st["store_id"].to_numpy()
    regions, region = np.unique(st["region"], return_inverse=True)
    markets, market = np.unique(st["dma"], return_inverse=True)
    share = np.cumsum([cfg.pattern_shares.get(x, 0) for x in PATTERNS])
    pattern = np.minimum(np.searchsorted(share, uniform(seed, "pattern", s_id) * share[-1], side="right"), len(PATTERNS) - 1)
    pattern[(pattern == PATTERNS.index("seasonal")) & (profile == list(PEAKS).index("flat"))] = 0       # nothing seasonal about it
    is_ = {x: (pattern == i)[:, None] for i, x in enumerate(PATTERNS)}
    u, pick = uniform(seed, "store chosen", s_id[:, None], store), uniform(seed, "store moves", s_id[:, None], store)

    by_region = np.stack([affinity[:, np.flatnonzero(region == r)[0]] for r in range(len(regions))], 1)
    rank = np.argsort(np.argsort(-by_region, axis=1), axis=1)
    homes = np.where(uniform(seed, "two regions", s_id) < .3, 2, 1)
    at_home = (rank < homes[:, None])[:, region]
    big = st["size_tier"].map({"small": 0, "medium": 1, "large": 2}).to_numpy()
    by_size = big[None, :] >= np.where(uniform(seed, "large only", s_id) < .5, 2, 1)[:, None]
    by_market = uniform(seed, "market", s_id[:, None], np.arange(len(markets)))[:, market] < .25
    chosen = np.where((uniform(seed, "by market", s_id) < .5)[:, None], by_market, by_size)

    ever = np.select([is_["regional"], is_["selected"]], [at_home & (u < .95), chosen], u < .95)
    entry = np.maximum(launch[first][:, None], _offsets(st["open_date"], world.as_of, -FAR)[None, :])
    exit_ = np.minimum(gone[first][:, None], _offsets(st["close_date"], world.as_of, FAR)[None, :])
    change = -integers(60, 560, seed, "change from", s_id)[:, None] + np.floor(pick * integers(60, 300, seed, "change lasts", s_id)[:, None]).astype(np.int64)
    entry = np.where(is_["expanding"] & (u > .2), np.maximum(entry, change), entry)
    exit_ = np.where(is_["contracting"] & (u > .25), np.minimum(exit_, change), exit_)
    core = ~is_["seasonal"] | (u < .25)
    ever &= exit_ > entry

    # Every SKU follows its style, except that small stores skip some sizes and colors.
    p = world.products
    fringe = (big == 0)[None, :] & (uniform(seed, "small store skips", p["sku_id"].to_numpy()[:, None], store) < .15) & (size[row] > 2)[:, None]
    i, j = np.nonzero(ever[row] & ~fringe & ~p["drop_ship"].to_numpy()[:, None])
    k = row[i]
    depth = integers(1, 6, seed, "presentation", s_id)
    middling = is_["intermittent"][:, 0]
    weight = (st["size_tier"].map({"small": .6, "medium": 1., "large": 1.7}).to_numpy() * np.exp(.25 * normal(seed, "store trade", store)))
    review = np.where(middling, integers(42, 71, seed, "review gap", s_id), 7)[row]
    return {"pair_sku": i, "pair_store": j, "entry": entry[k, j], "exit": exit_[k, j], "core": core[k, j], "presentation": np.where(middling[k], 1, depth[k] + (big[j] == 2)),
            "pair_weight": weight[j] / weight.sum() * affinity[k, j], "review_days": review, "pattern": pattern[row]}


def _catalog(cfg, s_id, first, size, sku, start, launch, gone, clear_from) -> dict:
    """Publication and onboarding, painted style by style. No demand rate is passed in, so a gap can't depend on one."""
    seed, days, n, m = cfg.seed, 1 - start, len(sku), len(s_id)
    online, hold = np.zeros((n, days), bool), np.zeros((n, days), bool)
    restriction, stage = np.full((n, days), -1, np.int8), np.full((n, days), -1, np.int8)
    cause = np.zeros((n, days), np.int8)
    u = {k: uniform(seed, k, s_id) for k in ("delayed", "delay cause", "backlog", "backlog cause", "variants", "recurring", "store only", "store only late", "clearance offline")}
    work = integers(2, 10, seed, "stage length", s_id[:, None], np.arange(len(WORK)))
    lead, late = integers(20, 61, seed, "setup before launch", s_id), np.clip(np.exp(3.5 + .6 * normal(seed, "delay length", s_id)), 10, 150).astype(int)
    backlog_until = integers(-600, 300, seed, "backlog until", s_id)
    held_back, extra = uniform(seed, "variant held back", sku), integers(20, 200, seed, "variant delay", s_id)
    variant_until = integers(-500, 200, seed, "variant until", s_id)
    gap_u = uniform(seed, "interruption", s_id[:, None], np.arange(60), np.arange(4)[:, None, None]).reshape(4, m, 60)
    length = np.clip(np.exp(np.log(18) + .9 * normal(seed, "interruption length", s_id[:, None], np.arange(60))), 2, 200).astype(int)
    rows, delays = [], (("content", "Content preparation"), ("photography", "Photography"), ("ready but unpublished", "Ready to publish"), ("unexplained delay", "Unknown"))

    for i in range(m):
        a, b = first[i], first[i] + size[i]
        born, end = launch[a], gone[a]
        if born > 0:
            continue
        everyone = np.arange(a, b)

        def span(d0, d1, end=end):
            return slice(max(d0 - start, 0), max(min(d1, end, 1) - start, 0))

        def record(name, d0, d1, which, i=i, end=end):
            if d1 > max(d0, start) and d0 <= 0 and len(which):
                rows.append((s_id[i], name, d0, min(d1, end), len(which), size[i]))

        # ---- the road to publication
        cuts, name = work[i].copy(), "launch lag"
        if u["backlog"][i] < cfg.backlog_share and born < start:
            name = "backlog"
            which = delays[int(u["backlog cause"][i] * 4)]
            stage[a:b, span(-FAR, backlog_until[i])] = STAGE[which[1]]
            live = backlog_until[i]
        else:
            begin = born - lead[i]
            if u["delayed"][i] < cfg.delay_share:
                name, held = delays[int(u["delay cause"][i] * 4)]
                if held != "Unknown":
                    cuts[STAGE[held]] += late[i]
            at = begin
            for k, d in enumerate(cuts):
                stage[a:b, span(at, at + d)] = k
                at += d
            if name == "unexplained delay":
                stage[a:b, span(at, at + late[i])] = STAGE["Unknown"]
                at += late[i]
            live = max(at, born)
        stage[a:b, span(live, FAR)] = STAGE["Published"]
        online[a:b, span(live, FAR)] = True
        cause[a:b, span(born, live)] = CAUSE[name]
        record(name, born, live, everyone)

        def offline(which, d0, d1, name, why, a=a):
            """Take SKUs that are live in this span off the site."""
            t = span(d0, d1)
            on = online[which, t]
            if not on.any():
                return
            block = stage[which, t]
            if why == "Content preparation":       # most of the fix is content, then checks, then waiting to go live
                x = np.linspace(0, 1, on.shape[1], endpoint=False)
                steps = np.select([x < .6, x < .85], [STAGE["Content preparation"], STAGE["Digital validation"]], STAGE["Ready to publish"])
                stage[which, t] = np.where(on, steps, block)
            else:
                stage[which, t] = np.where(on, STAGE[why], block)
            cause[which, t] = np.where(on, CAUSE[name], cause[which, t])
            online[which, t] = False
            record(name, d0, d1, which)

        # ---- some sizes or colors later than the rest
        if u["variants"][i] < cfg.variant_share and size[i] > 1:
            some = everyone[held_back[a:b] < .35][:size[i] - 1]
            if len(some):
                offline(some, live, live + extra[i] if born >= start else variant_until[i], "variant published late", "Attribute enrichment")

        # ---- interruptions arrive at random, however well the style sells
        often = u["recurring"][i] < cfg.recurring_share
        rate = cfg.interruptions_per_year * (8 if often else 1) / 365
        at = max(live, start)
        for g in range(60 if rate > 0 else 0):
            at += 1 + int(-np.log1p(-gap_u[0, i, g]) / rate)
            if at > min(0, end):
                break
            stop, kind = at + length[i, g], gap_u[1, i, g]
            if kind < .15:
                t = span(at, stop)
                on = online[a:b, t]
                hold[a:b, t] |= on
                restriction[a:b, t] = np.where(on, RESTRICTIONS.index("temporary_hold"), restriction[a:b, t])
                cause[a:b, t] = np.where(on, CAUSE["purchase hold"], cause[a:b, t])
                record("purchase hold", at, stop, everyone)
            elif kind < .35 and size[i] > 1:
                some = everyone[uniform(seed, "variant interrupted", sku[a:b], g) < .4][:size[i] - 1]
                if len(some):
                    offline(some, at, stop, "partial interruption", "Attribute enrichment")
            elif kind < .6:
                offline(everyone, at, stop, "unexplained interruption", "Unknown")
            else:
                offline(everyone, at, stop, "recurring" if often else "temporary", "Content preparation")
            at = stop

        # ---- business decisions come last, because they overrule the rest
        for on, d0, name in ((u["store only"][i] < cfg.store_only_share, born if u["store only late"][i] < .5 else max(born, -int(u["store only late"][i] * 700)), "store_only"),
                             (u["clearance offline"][i] < cfg.clearance_offline_share, clear_from[a], "clearance_offline")):
            if on and d0 < min(end, 1):
                t = span(d0, FAR)
                online[a:b, t] = hold[a:b, t] = False
                restriction[a:b, t], stage[a:b, t] = RESTRICTIONS.index(name), STAGE["Intentionally excluded"]
                cause[a:b, t] = CAUSE["store only" if name == "store_only" else "clearance"]
                record("store only" if name == "store_only" else "clearance", d0, FAR, everyone)

    axis = np.arange(start, 1)
    active = (axis >= launch[:, None]) & (axis < gone[:, None])
    gaps = pd.DataFrame(rows, columns=["style_id", "scenario", "start", "end", "skus", "style_skus"])
    return {"active": active, "online": online & active, "hold": hold & active, "restriction": np.where(active, restriction, -1).astype(np.int8),
            "stage": np.where(axis < gone[:, None], stage, -1).astype(np.int8), "cause": np.where(active, cause, 0).astype(np.int8), "gaps": gaps}


def day_factor(plan: Plan, cfg: ControlledConfig, dow: int, t: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What today does to every SKU's demand, in stores and online."""
    off = plan.start + t
    base = plan.season[plan.profile[rows], t] * plan.growth[plan.style_row[rows], t] * plan.wobble[plan.style_row[rows], off // 7 - plan.start // 7]
    clear = off >= plan.clear_from[rows]
    base = base * np.where(clear, cfg.clearance_lift, 1 + cfg.promo_lift * plan.discount[plan.class_row[rows], t]) * plan.active[rows, t]
    return base * DOW_STORE[dow], base * DOW_ONLINE[dow]


def store_keys(plan: Plan, world: World, cfg: ControlledConfig, stream: str, use: np.ndarray) -> np.ndarray:
    return prefix(cfg.seed, stream, world.products["sku_id"].to_numpy()[plan.pair_sku[use]], world.stores["store_id"].to_numpy()[plan.pair_store[use]])
