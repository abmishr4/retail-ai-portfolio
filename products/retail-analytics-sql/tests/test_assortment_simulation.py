"""M1A prototype: the simulated history must agree with itself and with the frozen tables."""
import ast
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics_sql.assortment import diagnostics
from analytics_sql.assortment import inventory as engine
from analytics_sql.assortment.availability import build_catalog, build_onboarding
from analytics_sql.assortment.contracts import (
    CONTRACTS,
    INVENTORY,
    INVENTORY_PROVENANCE,
    PROVENANCE,
    RESERVES,
    AssortmentConfig,
)
from analytics_sql.assortment.draws import uniform
from analytics_sql.assortment.events import number_episodes, offline_episodes, publication_events
from analytics_sql.assortment.scenarios import scenario_coverage
from analytics_sql.assortment.simulation import generate
from analytics_sql.assortment.source import Sources, load_sources
from analytics_sql.assortment.validation import (
    boundary_mismatch,
    check_inventory,
    failures,
    orders_while_unavailable,
    validate,
)

AS_OF = pd.Timestamp("2026-11-28")
CFG = AssortmentConfig(days=200, outage_share=1, onboarding_delay_share=1, restricted_gap_share=.3)


def assert_equal(a, b, obj="table"):
    """An exact match is quick to see. Anything else goes through pandas' slower comparison, which says what differs."""
    pd.testing.assert_frame_equal(a.head(0), b.head(0), obj=obj)
    if not a.equals(b):
        pd.testing.assert_frame_equal(a, b, obj=obj)


def ago(days):
    return AS_OF - pd.Timedelta(days=days)


@pytest.fixture(scope="module")
def src():
    """30 styles of 4 SKUs and 8 stores, including every lifecycle edge. Styles 20 and up are never ordered online."""
    rng = np.random.default_rng(1)
    rows = []
    for s in range(30):
        launch = ago(int(rng.integers(20, 180))) if s % 5 == 1 else ago(900)
        gone = ago(int(rng.integers(5, 150))) if s % 7 == 3 and s % 5 != 1 else pd.NaT
        rows += [(1000 + s * 4 + k, 100 + s, s % 3, ["flat", "summer", "winter"][s % 3], s == 9, launch, gone) for k in range(4)]
    products = pd.DataFrame(rows, columns=["sku_id", "style_id", "class_id", "season_profile", "drop_ship", "launch_date", "discontinue_date"])
    stores = pd.DataFrame({"store_id": range(101, 109), "region": ["North", "South"] * 4, "dc_zone": ["East", "West"] * 4,
                           "open_date": [ago(2000)] * 7 + [ago(90)], "close_date": pd.to_datetime([pd.NaT] * 6 + [ago(60), pd.NaT])})
    active = products["discontinue_date"].isna()
    gap = products["style_id"].isin([102, 105, 120, 122, 125, 128, 129]) & active
    catalog = pd.DataFrame({"sku_id": products["sku_id"], "is_active": active, "is_online": active & ~gap,
                            "offline_since": pd.to_datetime(pd.Series([ago(30)] * len(gap)).where(gap))})
    live = products[active & ~products["drop_ship"]]["sku_id"]
    snap = [(k, st, int(rng.poisson(1.2)), False) for k in live for st in range(101, 109) if st != 107 and rng.random() < .8]
    snap += [(k, dc, int(rng.poisson(6)), True) for k in products[active]["sku_id"] for dc in (901, 902)]
    n = 29000
    d, k, st = rng.integers(0, 741, n), rng.integers(0, len(products), n), rng.integers(0, 8, n)
    x = pd.DataFrame({"day": AS_OF - pd.to_timedelta(d, unit="D"), "store": st}).join(products.iloc[k].reset_index(drop=True))
    shop = stores.iloc[st].reset_index(drop=True)
    alive = (x["day"] >= x["launch_date"]) & ~(x["day"] >= x["discontinue_date"])
    trading = (x["day"] >= shop["open_date"]) & ~(x["day"] >= shop["close_date"])
    kind = np.where(rng.random(n) < .6, "sale", np.where(rng.random(n) < .5, "fulfilled", "dc_online"))
    online_ok = (x["style_id"] < 120) & ~(x["sku_id"].isin(products[gap]["sku_id"]) & (x["day"] >= ago(31)))
    x = x.assign(kind=kind, location_id=np.where(kind == "dc_online", 901 + st % 2, 101 + st), units=rng.integers(1, 4, n))
    x = x[alive & np.where(kind == "dc_online", True, trading) & ((kind == "sale") | online_ok)]
    x["clearance_units"] = np.where((x["kind"] == "sale") & (x["style_id"] % 4 == 0), x["units"], 0)
    use = x.groupby(["day", "sku_id", "location_id", "kind"], as_index=False)[["units", "clearance_units"]].sum()
    use = use.sort_values(["day", "sku_id", "location_id", "kind"], ascending=[False, True, True, True], ignore_index=True)
    orders = use[use["kind"] != "sale"][["day", "sku_id"]].drop_duplicates().sort_values(["sku_id", "day"], ignore_index=True)
    return Sources(AS_OF, products, stores, catalog, pd.DataFrame(snap, columns=["sku_id", "location_id", "units", "is_dc"]), use, orders)


@pytest.fixture(scope="module")
def made(src):
    return generate(CFG, src)


@pytest.mark.parametrize("method", ["evidence", "pattern"])
def test_everything_reconciles(src, made, method):
    cfg = replace(CFG, ranging_method=method)
    assert failures(validate(made if cfg == CFG else generate(cfg, src), src)) == {}


@pytest.fixture(scope="module")
def real():
    return load_sources()


@pytest.fixture(scope="module")
def real_35(real):
    return generate(AssortmentConfig(days=35), real)


def test_the_published_retailer_reconciles(real, real_35):
    h = real_35
    assert failures(validate(h, real)) == {}
    now = h.inventory[h.inventory["business_date"] == real.as_of]
    assert now["store_on_hand_units"].sum() == real.snapshot.loc[~real.snapshot["is_dc"], "units"].sum()
    assert h.inventory["business_date"].nunique() == 35 and h.inventory["sku_id"].isin(real.products["sku_id"]).all()
    # The known one-day difference between the order generator and the catalog is reported, not repaired.
    assert boundary_mismatch(real) == {"skus": 213, "offline_since": ["2026-08-31"], "last_online_order": "2026-08-29", "orders_on_the_day_before": 0}


def test_same_seed_same_history_and_a_new_seed_changes_it(src, made):
    before = np.random.get_state()[1].copy()
    again, other = generate(CFG, src), generate(replace(CFG, seed=8), src)
    for name, df in made.tables().items():
        assert_equal(df, again.tables()[name])
        assert not df.equals(other.tables()[name]), name
    assert failures(validate(other, src)) == {}
    assert (np.random.get_state()[1] == before).all()


def test_source_tables_are_not_changed(src):
    copies = {f.name: getattr(src, f.name).copy() for f in fields(src) if f.name != "as_of"}
    generate(CFG, src)
    for name, df in copies.items():
        assert_equal(df, getattr(src, name))


def test_a_short_window_is_the_end_of_a_long_one(src, made):
    short = generate(replace(CFG, days=40), src).inventory
    assert_equal(short, made.inventory[made.inventory["business_date"] > ago(40)].reset_index(drop=True))


def test_levels_match_a_plain_count_at_every_reserve():
    rng = np.random.default_rng(3)
    sku, loc, recv = rng.integers(0, 4, 400), rng.integers(0, 3, 400), rng.integers(-40, 1, 400)
    end = np.minimum(recv + rng.integers(0, 15, 400), 1)
    grid = engine._Grid(4, -30)
    got = engine._levels(grid, sku, loc, recv, end, 3)
    for day in range(-30, 1):
        there = (recv <= day) & (end > day)
        held = np.bincount(sku[there] * 3 + loc[there], minlength=12).reshape(4, 3)
        for k in RESERVES:
            assert (got[k][0][:, day + 30] == np.maximum(held - k, 0).sum(1)).all()
            assert (got[k][1][:, day + 30] == (held > k).sum(1)).all()


def test_losses_do_not_fade_toward_today(src):
    h = generate(replace(CFG, shrink_rate=1.), src).inventory
    ranged = h["store_sales_units"] + h["store_fulfilled_units"] - h["pass_through_units"]
    assert (-h["store_adjustments"] == ranged).all()


@pytest.mark.parametrize("reserve", RESERVES)
def test_the_reserve_is_taken_store_by_store(src, reserve):
    h = generate(replace(CFG, days=3, reserve=reserve), src).inventory
    now = h[h["business_date"] == AS_OF].set_index("sku_id")["available_units"]
    snap = src.snapshot[~src.snapshot["is_dc"]]
    right = (snap["units"] - reserve).clip(lower=0).groupby(snap["sku_id"]).sum()
    assert now.sub(right, fill_value=0).eq(0).all()
    if reserve == 2:
        chain = (snap.groupby("sku_id")["units"].sum() - reserve).clip(lower=0)
        assert right.sum() < chain.sum()     # taking it off the chain total would overstate what can be sold


def test_lifecycles(src, made):
    inv, r = made.inventory, made.ranging
    opened, closed = engine.offsets(src.stores["open_date"], AS_OF, engine.FAR), engine.offsets(src.stores["close_date"], AS_OF, 1)
    used = r.exit > r.entry
    assert (np.where(used, r.entry - opened, 0) >= 0).all() and (np.where(used, r.exit - closed, 0) <= 0).all()
    assert inv.loc[inv["business_date"] == ago(100), "stores_open"].eq(7).all()    # store 108 is not open yet
    assert inv.loc[inv["business_date"] == AS_OF, "stores_open"].eq(7).all()       # store 107 has closed
    last = inv.sort_values("business_date").groupby("sku_id").tail(1).set_index("sku_id")
    gone = src.products.dropna(subset=["discontinue_date"])["sku_id"]
    assert len(gone) and last.loc[gone, "store_on_hand_units"].eq(0).all()


@pytest.mark.parametrize("pattern", ["stable", "expanding", "contracting", "regional_rollout"])
def test_distribution_patterns(src, pattern):
    cfg = replace(CFG, pattern_shares={pattern: 1.}, ranging_method="pattern")
    flat = replace(src, products=src.products.assign(season_profile="flat", launch_date=ago(900), discontinue_date=pd.NaT),
                   catalog=src.catalog.assign(is_active=True), stores=src.stores.assign(open_date=ago(2000)))
    flat = replace(flat, products=flat.products.assign(discontinue_date=pd.to_datetime(flat.products["discontinue_date"])))
    h = generate(cfg, flat)
    assert not {k for k in failures(validate(h, flat)) if k.startswith("inventory")}
    carried = h.inventory.groupby("business_date")["stores_carrying"].sum()
    before, now = carried.iloc[:30].mean(), carried.iloc[-1]
    assert {"stable": before >= now, "expanding": before < now, "contracting": before > 1.05 * now, "regional_rollout": before < now}[pattern]
    if pattern == "regional_rollout":     # in the first phase only the home region carries the item
        r, region = h.ranging, src.stores["region"].to_numpy()
        early = (r.entry < -500) & (r.exit > -500)
        assert early.any() and (region[np.nonzero(early)[1]] == r.home_region[np.nonzero(early)[0]]).all()


def test_seasonal_range_shrinks_after_the_season(src):
    """Summer items lose their extra stores on September 30."""
    h = generate(replace(CFG, pattern_shares={"stable": 1.}, ranging_method="pattern"), src)
    k = src.products["sku_id"][(h.ranging.pattern == "seasonal") & (src.products["season_profile"] == "summer") & src.products["discontinue_date"].isna()]
    carried = h.inventory[h.inventory["sku_id"].isin(k)].groupby("business_date")["stores_carrying"].sum()
    assert len(k) and carried[pd.Timestamp("2026-09-29")] > carried[pd.Timestamp("2026-09-30")]


def test_no_online_order_falls_in_an_unavailable_period(src, made):
    assert orders_while_unavailable(made.catalog, src).empty
    one = src.online_orders.iloc[[0]]
    cut = made.catalog.copy()
    cut.loc[cut["sku_id"] == one["sku_id"].iloc[0], "is_purchasable"] = False
    assert len(orders_while_unavailable(cut, src))     # the check can fail


def test_proposed_outages_are_logged_even_when_refused(made):
    kept = made.outage_log["outcome"] == "kept"
    assert kept.any() and (made.outage_log["outcome"] == "contradicted by an order").any()
    # The selection bias the design document warns about: what survives sells less.
    assert made.outage_log.loc[kept, "style_order_days"].mean() < made.outage_log.loc[~kept, "style_order_days"].mean()


def test_partial_style_outages_leave_part_of_the_style_online(src, full):
    names = full.outage_log[(full.outage_log["scenario"] == "partial_style") & (full.outage_log["outcome"] == "kept")]
    assert len(names)
    style = src.products.set_index("sku_id")["style_id"]
    for r in names.itertuples():
        g = full.horizon_catalog[full.horizon_catalog["sku_id"].map(style) == r.style_id]
        on_day = g[(g["effective_from"] <= r.start) & ~(g["effective_to"] <= r.start)]
        assert on_day["is_online"].any() and (~on_day["is_online"]).sum() == r.skus


def test_onboarding_follows_the_catalog(src, full):
    s = full.onboarding
    offline = full.catalog[full.catalog["is_active"] & ~full.catalog["is_online"]]
    held = s.merge(offline, on="sku_id", suffixes=("", "_c"))
    held = held[(held["effective_from"] >= held["effective_from_c"]) & ~(held["effective_from"] >= held["effective_to_c"])]
    assert len(held) and (held["stage"] != "Published").all()
    excluded = offline[offline["restriction_category"] == "store_only"]["sku_id"]
    assert len(excluded) and set(s.loc[s["stage"] == "Intentionally excluded", "sku_id"]) == set(excluded)
    # Some gaps are left unexplained. The fixture has few gaps, so look across seeds.
    assert any((build_onboarding(src, build_catalog(src, c)[0], c)["stage"] == "Unknown").any() for c in (replace(CFG, seed=x) for x in range(5)))
    assert s[s["effective_to"].isna() & ~s["stage"].isin(["Published", "Unknown", "Intentionally excluded"])]["sku_id"].nunique()


def _catalog(*rows):
    """(sku, days ago from, days ago to or None, active, online, left censored)"""
    cat = pd.DataFrame([(k, ago(a), pd.NaT if b is None else ago(b), act, on, on, None, ago(a), cens, 0,
                         "derived" if not act else "reconstructed" if on else "observed" if b is None else "simulated", None, b is None)
                        for k, a, b, act, on, cens in rows], columns=list(CONTRACTS["catalog_availability"].columns))
    return cat.assign(offline_episode=number_episodes(cat))


def test_events_for_recurring_gaps_and_censored_history():
    cat = _catalog(
        (1, 100, 80, True, True, True), (1, 80, 70, True, False, False), (1, 70, 50, True, True, False), (1, 50, None, True, False, False),
        (2, 90, 60, True, False, False), (2, 60, None, True, True, False),      # launched in the window, published late
        (3, 100, 40, True, False, True), (3, 40, None, True, True, False),      # already offline when the window opened
        (4, 100, None, True, True, True),                                       # online throughout: nothing to report
        (5, 90, 10, True, True, False), (5, 10, None, False, False, False),     # discontinued
        (6, 30, None, True, False, False))                                      # never published
    e = publication_events(cat)
    assert not CONTRACTS["publication_events"].problems(e)
    seen = {k: list(g[["event_type", "previous_state_duration", "duration_is_minimum"]].itertuples(index=False, name=None)) for k, g in e.groupby("sku_id")}
    assert seen[1] == [("removal", 20, True), ("restoration", 10, False), ("repeat_removal", 20, False)]
    assert seen[2] == [("first_publication", 30, False)]
    assert seen[3] == [("publication_history_unknown", 60, True)]
    assert [x[0] for x in seen[5]] == ["first_publication", "discontinuation"] and pd.isna(seen[5][0][1])
    assert 4 not in seen and 6 not in seen
    gaps = offline_episodes(cat, AS_OF).set_index(["sku_id", "episode"])
    assert (gaps.loc[(1, 2), "days"], gaps.loc[(1, 2), "right_censored"]) == (51, True)     # today counts
    assert gaps.loc[(3, 1), "left_censored"] and gaps.loc[(6, 1), "right_censored"]


def test_a_purchase_hold_is_not_a_removal():
    cat = _catalog((1, 100, 50, True, True, True), (1, 50, 40, True, True, False), (1, 40, None, True, True, False))
    cat.loc[1, ["is_purchasable", "restriction_category"]] = False, "temporary_hold"
    assert publication_events(cat).empty


@pytest.mark.parametrize("table, change", [
    ("inventory", lambda d: d.assign(store_on_hand_units=d["store_on_hand_units"] + 1)),
    ("inventory", lambda d: pd.concat([d, d.iloc[[0]]], ignore_index=True)),
    ("inventory", lambda d: d.assign(business_date=d["business_date"] + pd.Timedelta(days=1))),
    ("catalog", lambda d: d.assign(effective_to=d["effective_to"] + pd.Timedelta(days=3))),
    ("catalog", lambda d: d.assign(is_active=False)),
    ("onboarding", lambda d: d.assign(stage="Published")),
    ("publication", lambda d: d.iloc[1:].reset_index(drop=True)),
    ("publication", lambda d: d.assign(event_date=d["event_date"] - pd.Timedelta(days=1)))])
def test_the_checks_catch_a_broken_history(src, made, table, change):
    assert failures(validate(replace(made, **{table: change(getattr(made, table))}), src))


def test_no_dates_after_the_as_of_date(made):
    for name, df in made.tables().items():
        for c in df.select_dtypes("datetime"):
            assert not (df[c] > AS_OF).any(), (name, c)


def test_scenarios_name_real_examples(src, made):
    found = scenario_coverage(made, src).set_index("number")
    assert len(found) == 12 and (found.loc[found["skus"] > 0, "example_sku"].isin(src.products["sku_id"])).all()
    assert found.loc[[4, 5, 10, 12], "skus"].gt(0).all()


def test_settings_are_checked():
    for bad in ({"reserve": 6}, {"days": 0}, {"days": 900}, {"pattern_shares": {"stable": .5}}, {"pattern_shares": {"other": 1.}}):
        with pytest.raises(ValueError):
            AssortmentConfig(**bad)


def test_the_prototype_stays_isolated():
    """The live report never imports it, and it never opens the evaluation truth, writes a file or reads the clock."""
    package = Path(engine.__file__).parent
    live = [f for f in package.parent.glob("*.py")]
    assert not any("assortment." in f.read_text(encoding="utf-8") or "import assortment" in f.read_text(encoding="utf-8") for f in live)
    for f in package.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert not any(w in text for w in ("ground_truth", "to_parquet", "to_csv", "write_text", "now()", "today()", "np.random.seed")), f.name
        for node in ast.parse(text).body:
            assert not isinstance(node, ast.Expr) or isinstance(node.value, ast.Constant), f.name     # nothing runs on import


# ---- M1A.1: the window that is asked for must not change what happened

WINDOWS = (1, 7, 35, 90, 120, 365, 731)


def _on_day(table, days, columns):
    """The state of every SKU on each day, so tables cut at different places can be compared."""
    ask = pd.DataFrame({"day": days}).merge(table[["sku_id"]].drop_duplicates(), how="cross").sort_values("day")
    got = pd.merge_asof(ask, table.sort_values("effective_from"), left_on="day", right_on="effective_from", by="sku_id")
    got = got[got["effective_from"].notna() & ~(got["effective_to"] <= got["day"])]
    return got.sort_values(["day", "sku_id"])[["day", "sku_id", *columns]].reset_index(drop=True)


STATE = ["is_active", "is_online", "is_purchasable", "restriction_category", "restriction_provenance", "state_provenance", "interval_from",
         "left_censored", "offline_episode", "effective_to"]


def _assert_window_agrees(short, full, days):
    first = AS_OF - pd.Timedelta(days=days - 1)
    look = pd.DatetimeIndex([first + pd.Timedelta(days=int(x)) for x in np.unique(np.linspace(0, days - 1, min(days, 40)).astype(int))]).as_unit("ns")
    for a, b, columns in ((short.catalog, full.catalog, STATE), (short.onboarding, full.onboarding, ["stage", "provenance", "catalog_provenance", "interval_from", "left_censored"])):
        assert_equal(_on_day(a, look, columns), _on_day(b, look, columns))
    # Dates, direction, classification, durations and censoring: all of it, not just the count.
    assert_equal(short.publication, full.publication[full.publication["event_date"] >= first].reset_index(drop=True))
    assert (short.catalog["effective_from"] >= first).all() and (short.catalog["interval_from"] <= short.catalog["effective_from"]).all()
    assert_equal(short.outage_log, full.outage_log)
    assert_equal(offline_episodes(short.horizon_catalog, AS_OF), offline_episodes(full.horizon_catalog, AS_OF))


@pytest.fixture(scope="module")
def full(src):
    return generate(replace(CFG, days=731), src)


@pytest.mark.parametrize("days", WINDOWS)
def test_every_window_tells_the_same_history(src, full, days):
    short = generate(replace(CFG, days=days), src)
    _assert_window_agrees(short, full, days)
    tail = full.inventory[full.inventory["business_date"] > ago(days)].reset_index(drop=True)
    assert_equal(short.inventory, tail)
    assert failures(validate(short, src)) == {}


def test_the_published_retailer_is_window_invariant(real, real_35):
    # Inventory is compared at full scale too, but on a window that is quick to build.
    full, short = generate(AssortmentConfig(days=120), real), real_35
    _assert_window_agrees(short, full, 35)
    assert_equal(short.inventory, full.inventory[full.inventory["business_date"] > ago(35)].reset_index(drop=True))


def test_a_cut_window_keeps_true_starts_and_episode_numbers(src, full):
    """A gap that began before the window is not unknown: its start is kept. Only the horizon hides a start."""
    short = generate(replace(CFG, days=7), src)
    cut = short.catalog[short.catalog["interval_from"] < short.catalog["effective_from"]]
    assert len(cut) and (~cut["left_censored"]).any() and cut["left_censored"].any()
    assert (cut.loc[cut["left_censored"], "interval_from"] == ago(730)).all()
    a, b = (offline_episodes(x.catalog, AS_OF).set_index(["sku_id", "episode"]) for x in (short, full))
    assert len(a) and a["days"].equals(b.loc[a.index, "days"]) and a["left_censored"].equals(b.loc[a.index, "left_censored"])
    assert b.index.get_level_values("episode").max() > 1
    # A SKU listed before the horizon may have had gaps nobody can see, so its labels are marked as partial.
    early = src.products.set_index("sku_id")["launch_date"] < ago(730)
    e = full.publication
    assert (e["history_is_partial"] == e["sku_id"].map(early)).all() and not (e["history_is_partial"] & (e["event_type"] == "first_publication")).any()


# ---- provenance

def test_only_recorded_facts_are_called_observed(src, full):
    c = full.horizon_catalog
    since = src.catalog.set_index("sku_id")["offline_since"].dropna()
    observed = c[c["state_provenance"] == "observed"].set_index("sku_id")
    assert set(observed.index) == set(since.index) and observed["interval_from"].eq(since.reindex(observed.index)).all()
    assert (c.loc[c["is_online"] & c["is_purchasable"], "state_provenance"] == "reconstructed").all()      # an assumption, even when online today
    assert (c.loc[~c["is_active"], "state_provenance"] == "derived").all()
    assert (c["observed_today"] == c["effective_to"].isna()).all()
    # An invented reason leaves the recorded gap recorded.
    excluded = c[c["restriction_category"] == "store_only"]
    assert len(excluded) and (excluded["state_provenance"] == "observed").all() and (excluded["restriction_provenance"] == "simulated").all()
    assert (c.loc[c["restriction_category"] == "temporary_hold", "state_provenance"] == "simulated").all()


def test_provenance_reaches_every_dataset(src, full):
    e, s, gaps = full.publication, full.onboarding, offline_episodes(full.horizon_catalog, AS_OF)
    assert not (e[["event_provenance", "type_provenance"]] == "observed").any().any()      # no source records a publication
    first = e[(e["event_type"] == "first_publication") & (e["previous_status"] == "not_listed")]
    assert len(first) and (first[["event_provenance", "type_provenance"]] == "reconstructed").all().all()
    since = src.catalog.set_index("sku_id")["offline_since"]
    real = e["new_status"].eq("offline") & e["event_date"].eq(e["sku_id"].map(since))
    assert real.any() and (e.loc[real, "event_provenance"] == "derived").all() and (e.loc[e["new_status"].eq("offline") & ~real, "event_provenance"] == "simulated").all()
    # A real removal that only counts as a repeat because of an invented gap says so in its label.
    repeat = e[real & (e["event_type"] == "repeat_removal")]
    assert len(repeat) and (repeat["type_provenance"] == "simulated").all()
    assert (e.loc[e["event_type"] == "restoration", "event_provenance"] == "simulated").all()
    assert (s.loc[s["stage"] == "Published", "provenance"] == "reconstructed").all() and (s.loc[s["stage"] != "Published", "provenance"] == "simulated").all()
    assert {"observed", "simulated"} <= set(s.loc[s["stage"] != "Published", "catalog_provenance"].dropna())
    assert set(gaps["provenance"]) == {"observed", "simulated"} and (gaps["provenance"].eq("observed") == gaps["right_censored"]).all()
    known = gaps["restriction_category"].notna()
    assert known.any() and (gaps.loc[known, "restriction_provenance"] == "simulated").all() and (gaps.loc[known, "provenance"] == "observed").all()
    assert set(INVENTORY_PROVENANCE) == set(INVENTORY.columns) and set(INVENTORY_PROVENANCE.values()) <= set(PROVENANCE)
    assert set(scenario_coverage(full, src)["provenance"]) <= set(PROVENANCE)


# ---- stores that sold a SKU but have no row for it today

def test_a_store_without_a_row_today_carried_what_it_sold(src, made):
    r, (sku, store, day, _) = made.ranging, engine.store_lines(src)
    vendor = src.products["drop_ship"].to_numpy()
    lines = r.inferred[sku, store]
    assert lines.any() and not r.listed[sku[lines], store[lines]].any()
    ok = r.covers(sku, store, day)
    opening = np.maximum(engine.offsets(src.products["launch_date"], AS_OF, engine.FAR)[sku], engine.offsets(src.stores["open_date"], AS_OF, engine.FAR)[store])
    assert not ok[vendor[sku]].any() and (day[~ok & ~vendor[sku]] == opening[~ok & ~vendor[sku]]).all()     # only a sale on the very first day is left over
    assert (r.exit[r.inferred] <= 0).all()                         # so today's list of stores is still the snapshot's
    now = made.inventory[made.inventory["business_date"] == AS_OF]
    assert now["stores_carrying_inferred"].eq(0).all() and made.inventory["stores_carrying_inferred"].gt(0).any()


def test_stock_is_received_before_the_day_it_is_sold(src):
    """Pass-through must not be hidden as stock that arrives and leaves on one day."""
    end = np.arange(-300, 1)
    got = engine._received(end, np.full(301, 5.), np.zeros(301), np.full(301, 7), np.zeros(301, int))
    assert (got < end).all()
    one = replace(src, snapshot=src.snapshot.iloc[:0], consumption=src.consumption.query("kind == 'sale'").iloc[[0]].assign(units=3, clearance_units=0))
    h = generate(replace(CFG, shrink_rate=0.), one).inventory
    sold = h[h["store_sales_units"] > 0]
    assert len(sold) == 1 and sold["store_opening_units"].item() == 3 and sold["store_receipts"].item() == 0 and sold["store_on_hand_units"].item() == 0


def test_vendor_items_are_kept_apart(src, made):
    vendor = made.inventory["sku_id"].isin(src.products.loc[src.products["drop_ship"], "sku_id"])
    used = made.inventory["store_sales_units"] + made.inventory["store_fulfilled_units"]
    assert used[vendor].sum() > 0 and (made.inventory.loc[vendor, "vendor_direct_units"] == used[vendor]).all()
    assert made.inventory.loc[~vendor, "vendor_direct_units"].eq(0).all() and made.inventory.loc[vendor, "store_on_hand_units"].eq(0).all()


def test_support_accounts_for_every_unit(src, made):
    got = diagnostics.distribution_support(made, src)
    by, inv = got.groupby("support")["units"].sum(), made.inventory
    assert set(got["support"]) <= set(diagnostics.SUPPORT)
    assert by.sum() == inv["store_sales_units"].sum() + inv["store_fulfilled_units"].sum()
    assert by.get("vendor", 0) + by.get("unsupported", 0) == inv["pass_through_units"].sum()


# ---- scenarios the sales don't support

@pytest.mark.parametrize("pattern", ["regional_rollout", "expanding"])
def test_a_contradicted_pattern_is_not_applied(src, pattern):
    cfg = replace(CFG, pattern_shares={pattern: 1.})
    h, plain = generate(cfg, src), generate(replace(cfg, pattern_shares={"stable": 1.}), src)
    refused = h.ranging.outcome == "contradicted"
    assert refused.any() and (h.ranging.contradicting_units[refused] > 0).all()
    flat = refused & (plain.ranging.pattern == "stable")
    assert flat.any() and (h.ranging.entry[flat] == plain.ranging.entry[flat]).all()
    # The contract still holds them when asked, and says that sales disagree.
    forced = generate(replace(cfg, ranging_method="pattern"), src)
    assert forced.inventory["pass_through_units"].sum() > 5 * h.inventory["pass_through_units"].sum()
    row = diagnostics.deferred_scenarios(h).set_index("scenario").loc[pattern]
    assert row["designation"] == "deferred" and row["contradicted"] == refused.sum() and row["proposed"] == row["contradicted"] + row["compatible"]


def test_scenarios_say_what_can_be_believed(src, full):
    got = scenario_coverage(full, src).set_index("number")
    assert got.loc[[1, 2, 6, 7], "designation"].eq("credible").all() and got.loc[3, "designation"] == "deferred"
    assert got.loc[[3, 4, 5, 8, 9, 10, 11, 12], "credible_skus"].eq(0).all()
    refused = replace(full, outage_log=full.outage_log.assign(outcome="contradicted by an order"))
    assert scenario_coverage(refused, src).set_index("number").loc[5, "designation"] == "contradicted"


def test_outage_counts_keep_their_units(src, full):
    f, log = diagnostics.outage_funnel(full, src), full.outage_log
    assert log["proposal_id"].is_unique and f["proposals"] == len(log)
    assert f["simulated_offline_spells"] == f["sku_intervals_kept"] - f["of_those_purchase_holds"]
    assert f["observed_offline_spells"] == src.catalog["offline_since"].notna().sum()
    assert ((log["contradicting_skus"] > 0) == (log["outcome"] == "contradicted by an order")).all()
    a = diagnostics.outage_acceptance(log)
    assert a.groupby("dimension")["proposals"].sum().eq(len(log)).all() and a.groupby("dimension")["kept"].sum().eq(f["proposals_kept"]).all()


# ---- clearance

def test_past_clearance_sales_are_not_current_clearance_stock(src):
    sku = src.snapshot.loc[~src.snapshot["is_dc"] & (src.snapshot["units"] > 0), "sku_id"].unique()[:3]
    rows = [(ago(60), sku[0], 101, "sale", 2, 2), (ago(5), sku[0], 101, "sale", 1, 0),     # was on clearance, sells at full price now
            (ago(60), sku[1], 101, "sale", 2, 2),                                          # nothing sold lately: can't tell
            (ago(5), sku[2], 101, "sale", 2, 2)]                                           # selling at clearance now
    use = pd.DataFrame(rows, columns=list(src.consumption.columns)).sort_values("day", ascending=False, ignore_index=True)
    one = replace(src, consumption=use)
    h = generate(replace(CFG, clearance_days=28), one)
    got = diagnostics.clearance_status(h, one).set_index("sku_id").loc[sku]
    assert got["clearance_sales_units"].tolist() == [2, 2, 2]
    assert got["stock_status"].tolist() == ["not clearance (proxy)", "uncertain", "clearance (proxy)"]
    assert got["clearance_units_today"].tolist() == [0, 0, got["store_on_hand_units"].iloc[2]]
    assert h.inventory["clearance_sales_units"].sum() == 6 and "is_purchasable_today" in got


# ---- batches, draws and settings

@pytest.mark.parametrize("size", [1, 7, 50, 10_000])
def test_batch_size_changes_nothing(src, made, size):
    assert_equal(generate(CFG, src, batch_size=size).inventory, made.inventory)
    parts = list(engine.inventory_batches(src, CFG, made.ranging, size))
    assert_equal(pd.concat(parts, ignore_index=True), made.inventory)


def test_draws_depend_only_on_their_keys():
    a = uniform(7, "x", np.arange(200)[:, None], np.arange(200))
    assert (a[50:60, 3] == uniform(7, "x", np.arange(50, 60), 3)).all()
    assert ((a >= 0) & (a < 1)).all() and abs(a.mean() - .5) < .01 and abs(a.var() - 1 / 12) < .002
    assert abs(np.corrcoef(a[:-1].ravel(), a[1:].ravel())[0, 1]) < .02 and len(np.unique(a)) == a.size
    assert (a[:, 0] != uniform(7, "y", np.arange(200), 0)).all() and (a[:, 0] != uniform(8, "x", np.arange(200), 0)).all()


def test_setting_boundaries():
    shares = ("intermittent_share", "shrink_rate", "outage_share", "onboarding_delay_share", "restricted_gap_share")
    for name in shares:
        for bad in (-.01, 1.01, float("nan")):
            with pytest.raises(ValueError):
                AssortmentConfig(**{name: bad})
        assert getattr(AssortmentConfig(**{name: 0}), name) == 0 and getattr(AssortmentConfig(**{name: 1}), name) == 1
    for bad in ({"pattern_shares": {"stable": 1.5, "expanding": -.5}}, {"pattern_shares": {"stable": float("nan")}}, {"pattern_shares": {}},
                {"clearance_days": 0}, {"clearance_days": -1}, {"clearance_days": 91}, {"clearance_days": 2.5}, {"seed": -1}, {"days": 7.}, {"days": True},
                {"ranging_method": "other"}):
        with pytest.raises(ValueError):
            AssortmentConfig(**bad)
    assert AssortmentConfig(clearance_days=1).clearance_days == 1 and AssortmentConfig(clearance_days=90, days=731).days == 731


def test_checking_in_parts_finds_the_same(src, made):
    broken = made.inventory.assign(store_on_hand_units=made.inventory["store_on_hand_units"] + 1)
    for table in (made.inventory, broken):
        assert check_inventory(table, src, parts=1) == check_inventory(table, src, parts=7)
    assert sum(check_inventory(broken, src, parts=7).values()) > 0


def test_batch_size_must_be_positive(src):
    with pytest.raises(ValueError):
        generate(CFG, src, batch_size=0)
