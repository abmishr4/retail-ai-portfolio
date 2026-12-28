"""M1C: the forward simulation. A few classes over a shortened horizon, which gives the same results as a full run for them."""
import ast
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics_sql.assortment.controlled import diagnostics, engine, evaluation, observable
from analytics_sql.assortment.controlled.config import (
    CONTRACTS,
    NAMESPACE,
    OUTCOMES,
    PATTERNS,
    RESERVES,
    ControlledConfig,
)
from analytics_sql.assortment.controlled.plan import CAUSE, build_plan
from analytics_sql.assortment.controlled.validation import _covered, failures, reconcile, validate
from analytics_sql.assortment.controlled.world import load_world
from retail_core import db

CFG = ControlledConfig(horizon=400, days=400, warmup=60)
SHORT = ControlledConfig(horizon=80, days=80, warmup=10, interruptions_per_year=2.)
TABLES = list(CONTRACTS)


def assert_equal(a, b, obj="table"):
    """An exact match is quick to see. Anything else goes through pandas' slower comparison, which says what differs."""
    pd.testing.assert_frame_equal(a.head(0), b.head(0), obj=obj)
    if not a.equals(b):
        pd.testing.assert_frame_equal(a, b, obj=obj)


@pytest.fixture(scope="module")
def everything():
    return load_world()


def classes_of(everything, singles, runs):
    """Classes whose styles are one SKU each (many styles for few SKUs), and classes with sizes; smallest first."""
    p = everything.products[~everything.products["drop_ship"]]
    size = p.groupby("class_id").agg(skus=("sku_id", "size"), styles=("style_id", "nunique")).sort_values("skus")
    single = size["skus"] < 1.6 * size["styles"]
    return replace(everything, products=everything.products[everything.products["class_id"].isin([*size.index[single][-singles:], *size.index[~single][:runs]])].reset_index(drop=True))


@pytest.fixture(scope="module")
def world(everything):
    return classes_of(everything, 5, 2)


@pytest.fixture(scope="module")
def small(everything):
    """A smaller world and a shorter history, for tests that have to simulate it again."""
    w = classes_of(everything, 1, 1)
    plan = build_plan(w, SHORT)
    return w, plan, *evaluation.run(SHORT, w, plan)


@pytest.fixture(scope="module")
def plan(world):
    return build_plan(world, CFG)


@pytest.fixture(scope="module")
def made(world, plan):
    return evaluation.run(CFG, world, plan)


@pytest.fixture(scope="module")
def obs(made):
    return made[0]


@pytest.fixture(scope="module")
def truth(made):
    return made[1]


def alternative(world, plan, cfg=SHORT):
    return observable.assemble(cfg, world, plan, observable.execute(cfg, world, plan))


def assert_same(a, b, names=TABLES):
    for name in names:
        assert_equal(getattr(a, name), getattr(b, name), obj=name)


# ---- consistency and reproducibility

def test_every_check_passes(world, obs, truth):
    assert failures(validate(obs, world)) == {} and failures(reconcile(obs, truth, world)) == {}


@pytest.mark.parametrize("table, change", [
    ("inventory_daily", lambda d: d.assign(store_on_hand_units=d["store_on_hand_units"] + 1)),
    ("inventory_daily", lambda d: d.assign(available_r2=d["available_r2"] + 1)),
    ("store_transactions", lambda d: d.iloc[1:]),
    ("online_transactions", lambda d: d.assign(units=d["units"] + 1)),
    ("store_assortment", lambda d: d.iloc[::2]),
    ("catalog_availability", lambda d: d.assign(is_purchasable=False)),
    ("catalog_availability", lambda d: d.assign(effective_to=d["effective_to"] + pd.Timedelta(days=2))),
    ("publication_events", lambda d: d.assign(event_date=d["event_date"] - pd.Timedelta(days=1)))])
def test_the_checks_catch_a_broken_history(world, obs, table, change):
    assert failures(validate(replace(obs, **{table: change(getattr(obs, table))}), world))


def test_same_seed_same_world_and_another_seed_another_valid_one(small):
    world, plan, obs, truth = small
    before = np.random.get_state()[1].copy()
    copies = {f.name: getattr(world, f.name).copy() for f in fields(world) if f.name != "as_of"}
    assert_same(observable.simulate(SHORT, world, batch_classes=1), obs)          # and the batch size changes nothing
    cfg = replace(SHORT, seed=12)
    other, hidden = evaluation.simulate_with_truth(cfg, world)
    assert failures(validate(other, world)) == {} and failures(reconcile(other, hidden, world)) == {}
    assert not other.store_transactions.equals(obs.store_transactions) and other.simulation != obs.simulation
    assert (np.random.get_state()[1] == before).all()
    for name, df in copies.items():
        assert_equal(df, getattr(world, name))


def test_a_class_doesnt_depend_on_the_others(small, everything):
    world, plan, obs, truth = small
    one = int(world.products["class_id"].iloc[0])
    alone = observable.simulate(SHORT, everything, class_ids=[one])
    skus = world.products.loc[world.products["class_id"] == one, "sku_id"]
    for name in TABLES:
        full = getattr(obs, name)
        assert_equal(getattr(alone, name), full[full["sku_id"].isin(skus)].reset_index(drop=True), obj=name)


@pytest.mark.parametrize("days", [1, 30])
def test_a_shorter_window_shows_the_same_history(small, days):
    world, plan, obs, truth = small
    short = alternative(world, plan, replace(SHORT, days=days))
    first = world.as_of - pd.Timedelta(days=days - 1)
    for name in ("inventory_daily", "store_transactions", "online_transactions"):
        full = getattr(obs, name)
        assert_equal(getattr(short, name), full[full["business_date"] >= first].reset_index(drop=True), obj=name)
    for name in ("store_assortment", "catalog_availability", "onboarding_history"):
        full = getattr(obs, name)
        full = full[~(full["effective_to"] <= first)]
        assert_equal(getattr(short, name), full.assign(effective_from=full["effective_from"].clip(lower=first)).reset_index(drop=True), obj=name)
    full = obs.publication_events
    assert_equal(short.publication_events, full[full["event_date"] >= first].reset_index(drop=True))
    assert failures(validate(short, world)) == {}


# ---- cause comes before effect

CHANGE = -45      # days from the as-of date


def _shock(kind, plan):
    """The same plan up to CHANGE, and something different from then on."""
    t, n = CHANGE - plan.start, len(plan.launch)
    if kind == "catalog":
        online = plan.online.copy()
        online[: n // 2, t:] = False
        return replace(plan, online=online)
    if kind == "demand":
        growth = plan.growth.copy()
        growth[:, t:] *= 3
        return replace(plan, growth=growth)
    if kind == "stores leave":
        return replace(plan, exit=np.where(plan.pair_store % 2 == 0, np.minimum(plan.exit, np.maximum(CHANGE, plan.entry)), plan.exit))
    if kind == "stores join":
        return replace(plan, entry=np.where(plan.entry > CHANGE, CHANGE + 1, plan.entry))
    if kind == "clearance":
        return replace(plan, clear_from=np.where(plan.clear_from > CHANGE, CHANGE, plan.clear_from))
    discount = plan.discount.copy()
    discount[:, t:] = .5
    return replace(plan, discount=discount)


@pytest.mark.parametrize("kind", ["catalog", "demand", "stores leave", "stores join", "clearance", "promotion"])
def test_nothing_changes_before_its_cause(small, kind):
    world, plan, obs, truth = small
    other = alternative(world, _shock(kind, plan))
    at = world.as_of + pd.Timedelta(days=CHANGE)
    for name in ("inventory_daily", "store_transactions", "online_transactions"):
        a, b = (getattr(x, name) for x in (obs, other))
        assert_equal(a[a["business_date"] < at], b[b["business_date"] < at], obj=name)
        if (kind, name) != ("stores join", "online_transactions"):          # more stores need not change what the site sells
            assert not a[a["business_date"] >= at].reset_index(drop=True).equals(b[b["business_date"] >= at].reset_index(drop=True)), name
    a, b = (x.publication_events for x in (obs, other))
    assert_equal(a[a["event_date"] < at].reset_index(drop=True), b[b["event_date"] < at].reset_index(drop=True))
    for name in ("store_assortment", "catalog_availability", "onboarding_history"):
        a, b = (x[x["effective_from"] < at].assign(effective_to=lambda d: d["effective_to"].where(d["effective_to"] < at)).reset_index(drop=True)
                for x in (getattr(obs, name), getattr(other, name)))
        assert_equal(a, b, obj=name)


def test_replenishment_follows_sales_after_the_lead_time(small):
    world, plan, obs, truth = small
    other = alternative(world, _shock("demand", plan))
    at = world.as_of + pd.Timedelta(days=CHANGE)
    a, b = (x.inventory_daily.groupby("business_date")[["store_sales_units", "dc_to_store_units", "store_receipts", "dc_receipts"]].sum() for x in (obs, other))
    first = {c: (a[c] != b[c]).idxmax() for c in a}
    assert first["store_sales_units"] == at and first["dc_to_store_units"] >= at
    assert first["store_receipts"] >= at + pd.Timedelta(days=2) and first["dc_receipts"] >= at + pd.Timedelta(days=21)
    late = a.index >= at + pd.Timedelta(days=20)
    assert b.loc[late, "store_receipts"].sum() > 1.25 * a.loc[late, "store_receipts"].sum()


def test_customers_dont_depend_on_the_catalog_or_the_stock(small):
    """The same people want the same things, whether or not they can have them. So do unrelated parts of the plan."""
    world, plan, obs, truth = small
    open_all = evaluation.run(SHORT, world, plan.without_gaps(np.arange(len(plan.launch))))[1]
    columns = ["business_date", "sku_id", "intended_units"]
    assert_equal(open_all.online_demand[columns], truth.online_demand[columns])
    assert open_all.online_demand[["prevented_catalog_units", "prevented_restriction_units"]].to_numpy().sum() == 0
    calm = build_plan(world, replace(SHORT, interruptions_per_year=0, shrink_rate=0, supply_cut_share=0))
    for name in ("store_rate", "online_rate", "growth", "entry", "exit", "pattern"):
        assert (getattr(calm, name) == getattr(plan, name)).all()


# ---- distribution

def test_stores_sell_only_what_they_are_meant_to_carry(world, obs):
    inside = _covered(obs.store_transactions, obs.store_assortment, ["sku_id", "store_id"])
    s = obs.store_transactions
    assert inside.mean() > .95 and s.loc[~inside, "price_type"].eq("CLEARANCE").all()
    # What is sold outside follows an exit by less than the sell-through period.
    ends = obs.store_assortment.dropna(subset=["effective_to"]).sort_values("effective_to")
    out = s[~inside].sort_values("business_date")
    out = pd.merge_asof(out, ends[["sku_id", "store_id", "effective_to"]], left_on="business_date", right_on="effective_to", by=["sku_id", "store_id"])
    out = out[out["business_date"] >= obs.first_day + pd.Timedelta(days=CFG.sell_through_days)]
    assert len(out) and (out["business_date"] - out["effective_to"]).dt.days.max() < CFG.sell_through_days


def test_regional_products_stay_in_their_regions(world, obs, truth):
    skus = truth.products.query("pattern == 'regional' and not drop_ship")["sku_id"]
    region = world.stores.set_index("store_id")["region"]
    s = obs.store_transactions[obs.store_transactions["sku_id"].isin(skus)]
    assert s.groupby("sku_id")["store_id"].agg(lambda x: x.map(region).nunique()).max() <= 2
    peak = diagnostics.peak_stores(obs).set_index("sku_id").loc[lambda x: x.index.isin(skus)]
    assert len(peak) > 5 and peak["peak"].max() < 40 and (peak["now"] / peak["peak"]).median() > .85     # narrow, and not shrinking


def test_expansion_and_contraction_are_real(obs, truth):
    pattern = obs.inventory_daily["sku_id"].map(truth.products.set_index("sku_id")["pattern"])
    old = obs.inventory_daily.groupby("sku_id")["business_date"].transform("min") == obs.first_day
    i = obs.inventory_daily[old]
    by = i.groupby([pattern[old], "business_date"])["stores_assigned"].mean().unstack(0)
    assert by["expanding"].iloc[-1] > 1.4 * by["expanding"].iloc[0] and by["contracting"].iloc[-1] < .7 * by["contracting"].iloc[0]
    assert abs(by["chain_wide"].iloc[-1] / by["chain_wide"].iloc[0] - 1) < .1


def test_two_products_with_the_same_stores_today_and_different_pasts(obs, truth):
    """The comparison a report must be able to make, from observable data alone."""
    peak = diagnostics.peak_stores(obs).set_index("sku_id").join(truth.products.set_index("sku_id")["pattern"])
    a, b = (peak[(peak["pattern"] == x) & peak["now"].between(8, 22)] for x in ("regional", "contracting"))
    pairs = a.reset_index().merge(b.reset_index(), on="now", suffixes=("_regional", "_contracting"))
    assert ((pairs["peak_regional"] <= pairs["now"] + 3) & (pairs["peak_contracting"] >= 2 * pairs["now"])).any()


def test_seasonal_range_and_every_pattern(everything, world, obs, truth):
    assert set(build_plan(everything, replace(CFG, horizon=30, days=30, warmup=0)).pattern) == set(range(len(PATTERNS)))
    one = truth.products.merge(world.products[["sku_id", "season_profile"]], on="sku_id").query("pattern == 'seasonal' and not drop_ship")
    i = obs.inventory_daily[obs.inventory_daily["sku_id"].isin(one["sku_id"])]
    swing = i.groupby("sku_id")["stores_assigned"].agg(["min", "max"])
    assert len(swing) and (swing["max"] > 1.8 * swing["min"]).mean() > .7


# ---- stock

def test_reserves_are_taken_store_by_store(world, plan, obs):
    i = obs.inventory_daily
    assert (i["store_on_hand_units"] - i["available_r1"] == i["stores_stocked"]).all()
    chain = (i["store_on_hand_units"] - 2 * i["stores_carrying"]).clip(lower=0)
    assert (i["available_r2"] >= chain).all() and (i["available_r2"] > chain).any()       # some stores have none to hold back
    today = i[i["business_date"] == world.as_of]
    left = [today["store_on_hand_units"].sum(), *(today[f"available_r{k}"].sum() for k in RESERVES[1:])]
    assert all(x > y for x, y in zip(left, left[1:], strict=False)) and left[-1] > 0      # deep enough for every reserve to matter


def test_a_class_can_have_its_own_reserve(small):
    world, plan, obs, truth = small
    cls = int(world.products.loc[~world.products["drop_ship"], "class_id"].iloc[0])
    cfg = replace(SHORT, horizon=30, days=30, warmup=0, reserve=0, reserve_by_class={cls: 5})
    i = observable.simulate(cfg, world).inventory_daily
    mine = i["sku_id"].map(world.products.set_index("sku_id")["class_id"]) == cls
    assert (i["available_to_promise"] <= i["dc_on_hand_units"] + i["available_r5"])[mine].all()
    assert (i["available_to_promise"] > i["dc_on_hand_units"] + i["available_r5"])[~mine].any()


def test_clearance_and_the_end_of_a_product(world, plan, obs):
    p = world.products.set_index("sku_id")
    gone = p["discontinue_date"].dropna()
    s = obs.store_transactions
    start = pd.Series(observable.day(world, np.clip(plan.clear_from, -9999, 9999)), world.products["sku_id"])
    late = s["business_date"] >= s["sku_id"].map(start)
    assert late.any() and s.loc[late, "price_type"].eq("CLEARANCE").all()
    cut = s[late].iloc[0]
    assert cut["unit_price"] == round(p.at[cut["sku_id"], "list_price"] * (1 - CFG.clearance_discount), 2)
    i = obs.inventory_daily[obs.inventory_daily["business_date"] >= obs.inventory_daily["sku_id"].map(start)]
    assert i["dc_to_store_units"].sum() == 0 and (i["clearance_units"] == i["store_on_hand_units"]).all()
    ended = obs.inventory_daily[obs.inventory_daily["sku_id"].isin(gone[gone > obs.first_day].index)].groupby("sku_id").tail(1)
    assert len(ended) and ended["store_on_hand_units"].eq(0).all() and ended["store_disposed_units"].sum() > 0


def test_intermittent_supply_empties_shelves_without_ending_the_range(obs, truth):
    i = obs.inventory_daily.assign(pattern=obs.inventory_daily["sku_id"].map(truth.products.set_index("sku_id")["pattern"]))
    t = i.groupby("pattern")[["stores_stocked", "stores_carrying"]].sum()
    out = 1 - t["stores_stocked"] / t["stores_carrying"]
    assert out["intermittent"] > 3 * out["chain_wide"]


# ---- catalog

def test_publication_history(world, obs, truth):
    e, c = obs.publication_events, obs.catalog_availability
    launch = world.products.set_index("sku_id")["launch_date"]
    first = e[e["event_type"] == "first_publication"]
    assert len(first) and (first["event_date"] >= first["sku_id"].map(launch)).all() and (first["event_date"] > first["sku_id"].map(launch)).any()
    assert {"restoration", "removal", "repeat_removal", "discontinuation"} <= set(e["event_type"])
    assert c["offline_episode"].max() > 2                                          # recurring
    style = world.products.set_index("sku_id")["style_id"]
    now = c[c["effective_to"].isna() & c["is_active"]]
    some = now.groupby(now["sku_id"].map(style))["is_online"].agg(["any", "all"])
    assert (some["any"] & ~some["all"]).any()                                       # part of a style is missing
    stage = obs.onboarding_history
    assert {"Photography", "Content preparation", "Ready to publish", "Published", "Unknown", "Intentionally excluded"} <= set(stage["stage"])
    held = c[c["restriction_category"] == "temporary_hold"]
    assert len(held) and held["is_online"].all() and not held["is_purchasable"].any()


def test_sales_after_a_publication(obs):
    got = diagnostics.after_publication(obs, 14)
    assert set(got["event_type"]) == {"first_publication", "restoration"} and not got.duplicated(["sku_id", "event_date"]).any()
    assert got["days_seen"].between(1, 14).all() and (got["days_seen"] < 14).any()
    o = obs.online_transactions
    for x in got.iloc[np.linspace(0, len(got) - 1, 25).astype(int)].itertuples():       # against a plain count
        mine = o[(o["sku_id"] == x.sku_id) & (o["business_date"] >= x.event_date) & (o["business_date"] < x.event_date + pd.Timedelta(days=x.days_seen))]
        assert x.units == mine["units"].sum() and x.sales == pytest.approx(mine["sales"].sum())
    assert got["units"].sum() > 0


def test_best_sellers_are_as_likely_to_be_missing(everything):
    """Gaps come from the publishing process, which is not told what sells."""
    plan = build_plan(everything, replace(CFG, horizon=731, days=731))
    process = ~np.isin(plan.cause, [0, CAUSE["store only"], CAUSE["clearance"]])
    share = process.sum(1) / np.maximum(plan.active.sum(1), 1)
    quarter = pd.qcut(pd.Series(plan.online_rate).rank(method="first"), 4, labels=False).to_numpy()
    rate = np.array([share[quarter == q].mean() for q in range(4)])
    assert rate.max() / rate.min() < 1.8
    top = plan.online_rate > np.quantile(plan.online_rate, .9)
    assert (process[top].sum(1) >= 21).sum() > 50                                   # weeks without the best sellers
    import inspect

    from analytics_sql.assortment.controlled import plan as module
    assert not {"rate", "store_rate", "online_rate", "demand"} & set(inspect.signature(module._catalog).parameters)


# ---- what customers do instead

def test_outcomes_add_up(truth):
    m = evaluation.measures(truth).set_index("measure")
    assert set(OUTCOMES) == set(m.index[1:]) and (m["units"].iloc[1:] > 0).all()
    assert m["units"].iloc[0] == m["units"].iloc[1:].sum() and m["intended_value"].iloc[0] == pytest.approx(m["intended_value"].iloc[1:].sum())
    assert m.loc[["lost", "unresolved"], "realized_value"].eq(0).all()
    q = truth.requests
    swap = q[q["outcome"] == "substituted"]
    assert (swap["intended_price"] != swap["realized_price"]).any()
    late = q[q["outcome"] == "recovered"]
    wait = (late["settled_date"] - late["request_date"]).dt.days
    assert wait.between(*CFG.defer_days).all() and (late["bought_sku_id"] == late["sku_id"]).all()


def test_waiting_customers_are_not_dropped_at_the_end(small):
    world, plan, obs, truth = small
    q = truth.requests
    open_ = q[q["outcome"] == "unresolved"]
    assert len(open_) and (open_["response"] == "defer").all() and (open_["request_date"] > world.as_of - pd.Timedelta(days=SHORT.defer_days[1])).all()
    asked = q[q["response"] == "defer"]
    assert asked["outcome"].isin(["recovered", "lost", "unresolved"]).all()
    assert set(q.loc[q["cause"] == "inventory", "available_at_request"]) == {0}


@pytest.mark.parametrize("response, allowed", [("lost", {"lost"}), ("substitute", {"substituted", "lost"}), ("store", {"shifted", "lost"}),
                                               ("defer", {"recovered", "lost", "unresolved"})])
def test_responses_follow_the_settings(small, response, allowed):
    world, plan, obs, truth = small
    cfg = replace(SHORT, horizon=40, days=40, warmup=0, response={c: {response: 1.} for c in SHORT.response})
    got, hidden = evaluation.simulate_with_truth(cfg, world)
    assert set(hidden.requests["outcome"]) <= allowed and len(hidden.requests)
    assert failures(reconcile(got, hidden, world)) == {}


def test_no_substitute_is_invented(small):
    """With nothing else on the site, everybody who would have switched is lost."""
    world, plan, obs, truth = small
    cfg = replace(SHORT, response={c: {"substitute": 1.} for c in SHORT.response})
    hidden = evaluation.run(cfg, world, replace(plan, online=np.zeros_like(plan.online)))[1]
    assert hidden.requests["outcome"].eq("lost").all()


# ---- the truth stays out of reach

def test_withholding_the_truth_changes_nothing(small):
    world, plan, obs, truth = small
    assert_same(alternative(world, plan), obs)


def test_the_observable_side_cant_reach_the_truth(obs):
    package = Path(engine.__file__).parent
    names = {n for f in fields(obs) for n in ([f.name] + (list(getattr(obs, f.name).columns) if f.name in CONTRACTS else []))}
    words = ("intended", "prevented", "lost_demand", "substitut", "shifted", "deferred", "pattern", "scenario", "cause", "_rate", "truth", "outcome")
    assert not [n for n in names if any(w in n for w in words)]
    assert all(name.startswith(NAMESPACE + "_") for name in obs.tables())
    for df in obs.tables().values():
        assert df["simulation"].eq(obs.simulation).all()
    for f in package.glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        imports = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        if f.name in ("observable.py", "engine.py", "plan.py", "world.py", "config.py"):
            assert "evaluation" not in imports and "diagnostics" not in imports, f.name


def test_it_reads_only_dimensions_and_writes_nothing(small):
    world, plan, obs, truth = small
    package, root = Path(engine.__file__).parent, Path(engine.__file__).parents[4]
    for f in package.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert not any(w in text for w in ("ground_truth", "to_parquet", "to_csv", "write_text", "now()", "today()", "np.random", "requests.get", "fact_", "planted_lift")), f.name
        for node in ast.parse(text).body:
            assert not isinstance(node, ast.Expr) or isinstance(node.value, ast.Constant), f.name
    live = [f for f in root.rglob("*.py") if "assortment" not in f.parts and "tests" not in f.parts and "controlled" in f.read_text(encoding="utf-8")]
    assert not live          # the report reaches it through assortment/examples.py alone, which has its own tests
    folders = [db.data_dir(), db.artifacts_dir()]
    before = {f: (f.stat().st_size, f.stat().st_mtime_ns) for d in folders for f in d.rglob("*") if f.is_file()}
    observable.simulate(replace(SHORT, horizon=5, days=5, warmup=0), world)
    assert before == {f: (f.stat().st_size, f.stat().st_mtime_ns) for d in folders for f in d.rglob("*") if f.is_file()}


# ---- net effect

def test_the_paired_effect_is_not_the_prevented_demand(small):
    world, plan, obs, truth = small
    sku = world.products["sku_id"].to_numpy()
    long = (plan.cause[:, SHORT.warmup:] == CAUSE["store only"]).sum(1) + (plan.cause[:, SHORT.warmup:] == CAUSE["backlog"]).sum(1) + (plan.cause[:, SHORT.warmup:] == CAUSE["temporary"]).sum(1)
    target = np.argsort(-(long * plan.online_rate))[:3]
    got = evaluation.paired_effect(SHORT, sku[target], world).set_index("scope")
    q = truth.requests
    gross = q[q["sku_id"].isin(sku[target]) & (q["request_date"] >= obs.first_day) & (q["cause"] != "inventory")]["intended_price"].sum()
    net = got.at["enterprise", "net_change"]
    assert 0 < net < gross                                             # some of it was bought anyway, elsewhere or later
    assert got.at["these SKUs", "always_published_online"] > got.at["these SKUs", "actual_online"]
    assert got.at["rest of their classes", "net_change"] < 0            # substitutes lose what they had gained
    assert got["net_change"].iloc[:2].sum() == pytest.approx(net, abs=.05)
    never = np.flatnonzero((plan.cause == 0).all(1) & plan.active.any(1))[:2]
    assert evaluation.paired_effect(SHORT, sku[never], world)["net_change"].eq(0).all()


# ---- settings

def test_settings_are_checked():
    good = {c: {"lost": 1.} for c in CFG.response}
    for bad in ({"seed": -1}, {"days": 0}, {"horizon": 800}, {"horizon": 100, "days": 101}, {"reserve": 6}, {"reserve_by_class": {1: 9}}, {"shrink_rate": -.1},
                {"vendor_fill": 1.1}, {"substitute_price_band": .5}, {"defer_days": (0, 5)}, {"defer_days": (9, 5)}, {"pattern_shares": {"regional": .5}},
                {"pattern_shares": {"other": 1.}}, {"response": {"catalog": {"lost": 1.}}}, {"response": good | {"catalog": {"lost": .9}}},
                {"response": good | {"catalog": {"lost": 1.5, "store": -.5}}}, {"response": good | {"catalog": {"lost": float("nan")}}}, {"demand_scale": -1}):
        with pytest.raises(ValueError):
            ControlledConfig(**bad)
    with pytest.raises(ValueError):
        observable.execute(CFG, None, None, batch_classes=0)
    for shares in CFG.response.values():
        assert sum(shares.values()) == pytest.approx(1)


def test_every_requested_scenario_is_reported(world, obs, truth):
    got = diagnostics.scenario_coverage(obs, truth, world)
    assert [int(x.split()[0]) for x in got["scenario"]] == list(range(1, 13)) and set(got["status"]) <= {"supported", "thin", "absent"}
    assert all(len(x) for x in (diagnostics.observed(obs, world) | diagnostics.hidden(obs, truth, world)).values())
