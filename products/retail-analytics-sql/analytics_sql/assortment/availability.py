"""Contracts B and C: catalog availability intervals, and the onboarding stage behind each of them.

Both cover the whole horizon; `events.clip` cuts the window that was asked for. Source facts come first (launch,
discontinuation, offline_since). Historical outages are proposed at random, before looking at sales, and kept only when
no online order contradicts them. That still favors slow sellers; the proposal log records by how much.
"""
from __future__ import annotations

from itertools import groupby

import numpy as np
import pandas as pd

from .contracts import (
    CATALOG,
    DERIVED,
    HORIZON,
    OBSERVED,
    ONBOARDING,
    RECONSTRUCTED,
    SIMULATED,
    STAGES,
    AssortmentConfig,
)
from .draws import exponential, integers, uniform
from .events import number_episodes
from .source import Sources

DAY = pd.Timedelta(days=1)
SPACING = 14        # least days online between two outages of one SKU
WORK = STAGES[:7]   # product setup to ready to publish
LOG = ("proposal_id", "style_id", "scenario", "start", "days", "skus", "style_skus", "age_days", "style_order_days",
       "order_days_per_sku_week", "contradicting_skus", "outcome")
SCENARIOS = ("temporary", "recurring", "partial_style", "temporary_hold")


def _ns(x) -> np.ndarray:
    return pd.DatetimeIndex(x).as_unit("ns").asi8


def build_catalog(src: Sources, cfg: AssortmentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the intervals, and one row per proposed outage with whether the frozen orders allowed it.

    A proposal is one style and one date range. It is kept whole or refused whole: one order for any of its SKUs on any
    of its days refuses it.
    """
    start, today = src.as_of - (HORIZON - 1) * DAY, src.as_of
    p = src.products.merge(src.catalog, on="sku_id", validate="one_to_one")
    p = p[p["launch_date"] <= today]
    seen = src.online_orders[src.online_orders["day"] >= start].sort_values(["sku_id", "day"])
    keys, at = np.unique(seen["sku_id"].to_numpy(), return_index=True)
    orders = dict(zip(keys.tolist(), np.split(_ns(seen["day"]), at[1:]), strict=False))       # sku -> its order days
    outages: dict[int, list] = {k: [] for k in p["sku_id"]}   # sku -> [from, to, online, restriction, state provenance]
    log = []
    ids = np.sort(p["style_id"].unique())
    draws = zip(uniform(cfg.seed, "outage", ids[:, None], np.arange(3)), integers(0, len(SCENARIOS), cfg.seed, "scenario", ids),
                integers(7, 46, cfg.seed, "outage length", ids[:, None], np.arange(3)), uniform(cfg.seed, "outage start", ids[:, None], np.arange(3)),
                5 * exponential(cfg.seed, "onboarding delay", ids[:, None], np.arange(4)).sum(1), strict=True)
    chance = dict(zip(p["sku_id"], uniform(cfg.seed, "partial style", p["sku_id"]), strict=True))

    for (style, g), (u, pick, size, spread, wait) in zip(p.groupby("style_id"), draws, strict=True):
        launch, end = g["launch_date"].iloc[0], g["discontinue_date"].iloc[0]
        end = today if pd.isna(end) else min(end - DAY, today)
        first = max(launch, start)
        since = g["offline_since"].dropna()
        if len(since):                         # offline today: a fact of the source catalog
            why = "store_only" if u[0] < cfg.restricted_gap_share else None
            for k, day in since.items():
                outages[g.at[k, "sku_id"]].append([max(day, first), pd.NaT, False, why, OBSERVED])
            end = min(end, since.min() - DAY)
        plans = []
        if launch > start and u[1] < cfg.onboarding_delay_share:
            plans.append(("onboarding_delay", launch, launch + (3 + int(wait)) * DAY, list(g["sku_id"])))
        if u[2] < cfg.outage_share:
            name = SCENARIOS[pick]
            chosen = list(g["sku_id"])
            if name == "partial_style":        # some sizes or colors, never all of them
                chosen = [k for k in chosen if chance[k] < .4][:max(len(chosen) - 1, 0)]
            for i in range(3 if name == "recurring" else 1):
                room = (end - first).days - int(size[i]) - 2
                if room > 0 and chosen:
                    a = first + (1 + int(spread[i] * room)) * DAY
                    plans.append((name, a, a + int(size[i]) * DAY, chosen))
        listed = max((min(end, today) - first).days + 1, 1)
        ordered = sum(len(orders.get(k, ())) for k in g["sku_id"])
        for i, (name, a, b, skus) in enumerate(plans):
            a_ns, b_ns = a.as_unit("ns").value, b.as_unit("ns").value
            clash = [k for k in skus if k in orders and np.diff(np.searchsorted(orders[k], [a_ns, b_ns]))[0] > 0]
            free = b <= end and all(b + SPACING * DAY <= x[0] or (pd.notna(x[1]) and x[1] + SPACING * DAY <= a) for k in skus for x in outages[k])
            ok = free and not clash
            if ok:
                for k in skus:
                    outages[k].append([a, b, name == "temporary_hold", "temporary_hold" if name == "temporary_hold" else None, SIMULATED])
            log.append((f"{style}-{i}", style, name, a, (b - a).days, len(skus), len(g), (a - launch).days, ordered,
                        7 * ordered / listed / len(g), len(clash), "kept" if ok else "contradicted by an order" if clash else "no room"))

    rows = []

    def add(sku, a, b, active, online, buy, why, censored, origin):
        rows.append((sku, a, b, active, online, buy, why, a, censored, 0, origin, SIMULATED if why else None, pd.isna(b)))

    for r in p.itertuples():
        begin, gone = max(r.launch_date, start), r.discontinue_date
        gone = gone if pd.notna(gone) and gone <= today else pd.NaT
        early = r.launch_date < start
        if pd.isna(gone) or gone > begin:
            at = begin
            for a, b, online, why, origin in sorted(outages[r.sku_id], key=lambda x: x[0]):
                if a > at:
                    add(r.sku_id, at, a, True, True, True, None, early and at == start, RECONSTRUCTED)
                add(r.sku_id, a, b, True, online, False, why, early and a == start, origin)
                at = b
            if pd.notna(at) and (pd.isna(gone) or at < gone):
                add(r.sku_id, at, gone, True, True, True, None, early and at == start, RECONSTRUCTED)
        if pd.notna(gone):
            add(r.sku_id, max(gone, start), pd.NaT, False, False, False, None, gone < start, DERIVED)
    out = pd.DataFrame(rows, columns=list(CATALOG.columns))
    for c in ("effective_from", "effective_to", "interval_from"):
        out[c] = pd.to_datetime(out[c]).astype("datetime64[ns]")
    for c in ("restriction_category", "restriction_provenance"):
        out[c] = out[c].astype("str").where(out[c].notna())
    out = out.sort_values(["sku_id", "effective_from"], ignore_index=True)
    return out.assign(offline_episode=number_episodes(out)), pd.DataFrame(log, columns=list(LOG))


def build_onboarding(src: Sources, catalog: pd.DataFrame, cfg: AssortmentConfig) -> pd.DataFrame:
    """Stages are simulated around the whole-horizon catalog, never the other way round. No cause is read from sales."""
    start, today = src.as_of - (HORIZON - 1) * DAY, src.as_of
    style_of = src.products.set_index("sku_id")["style_id"].to_dict()
    launched = src.products.set_index("sku_id")["launch_date"].to_dict()
    ids, step = np.unique(list(style_of.values())), np.arange(len(WORK))
    draws = dict(zip(ids, zip(uniform(cfg.seed, "stage", ids[:, None], np.arange(2)), uniform(cfg.seed, "skipped stage", ids[:, None], step),
                              integers(1, 9, cfg.seed, "stage length", ids[:, None], step), strict=True), strict=True))
    rows = []

    def work(sku, a, b, length, kept, partial, behind):
        """Preparation from a to b. An unfinished gap can stop at any stage; a finished one ends ready to publish."""
        stages = [x for x, u in zip(WORK, kept, strict=True) if u < .85] or [WORK[0]]
        if partial is not None:
            stages = stages[:1 + int(partial * len(stages))]
        size = np.cumsum([length[WORK.index(x)] for x in stages])
        days = (b - a).days
        cuts = np.unique(np.minimum(np.concatenate([[0], np.ceil(size[:-1] * min(1, days / size[-1])).astype(int)]), days - 1), return_index=True)
        at = [a + int(x) * DAY for x in cuts[0]] + [None if partial is not None else b]
        rows.extend((sku, stages[i], at[j], at[j + 1], at[j], False, SIMULATED, behind) for j, i in enumerate(cuts[1]))

    for sku, group in groupby(catalog[catalog["is_active"]].itertuples(), lambda x: x.sku_id):
        g = list(group)
        u, kept, length = draws[style_of[sku]]
        if launched[sku] >= start:             # launched inside the window, so preparation before launch can be shown
            before = max(launched[sku] - int(length.sum()) * DAY, start)
            if before < launched[sku] and g[0].is_online:
                work(sku, before, launched[sku], length, kept, None, None)
        for i, x in enumerate(g):
            a, b = x.effective_from, x.effective_to
            if x.is_online:
                stage = "Published"
            elif x.restriction_category == "store_only":
                stage = "Intentionally excluded"
            elif u[0] < .3 and not (i == 0 and launched[sku] >= start):
                stage = "Unknown"
            else:
                work(sku, a, today + DAY if pd.isna(b) else b, length, kept, u[1] if pd.isna(b) else None, x.state_provenance)
                continue
            if rows and rows[-1][0] == sku and rows[-1][1] == stage == "Published" and rows[-1][3] == a:
                rows[-1] = (*rows[-1][:3], b, *rows[-1][4:])     # a hold does not unpublish a page
            else:
                rows.append((sku, stage, a, b, a, x.left_censored, RECONSTRUCTED if stage == "Published" else SIMULATED, x.state_provenance))
    out = pd.DataFrame(rows, columns=list(ONBOARDING.columns))
    out["catalog_provenance"] = out["catalog_provenance"].astype("str").where(out["catalog_provenance"].notna())
    for c in ("effective_from", "effective_to", "interval_from"):
        out[c] = pd.to_datetime(out[c]).astype("datetime64[ns]")
    return out.sort_values(["sku_id", "effective_from"], ignore_index=True)
