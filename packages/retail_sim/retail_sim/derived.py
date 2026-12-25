"""Tables derived from the catalog and the order history."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .catalog import COMPLEMENTS, DC_NODES, REGIONS
from .orders import CHANNEL_WEIGHTS

GAP_HEAVY_CLASSES = {"Candles": 0.3, "Wall Decor": 0.25, "Planters": 0.25}
SHORT_PICK_HOT_CLASSES = {"Womens Sneakers": 1.8, "Bath Towels": 1.6}
CVR = {"Organic Search": 0.028, "Paid Search": 0.032, "Email": 0.045, "Direct": 0.035,
       "Paid Social": 0.012, "SMS": 0.05}


def pick_online_gaps(rng, styles: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """Styles sold in stores but missing from the website for the last 90 days (planted)."""
    names = classes.set_index("class_id")["class_name"]
    cname = styles["class_id"].map(names).to_numpy()
    p = np.array([GAP_HEAVY_CLASSES.get(c, 0.035) for c in cname])
    eligible = styles["evergreen"].to_numpy() & ~classes.set_index("class_id").loc[styles["class_id"], "drop_ship"].to_numpy()
    eligible &= styles["popularity_rank"].to_numpy() > 1  # keep each class's top seller online
    pick = eligible & (rng.random(len(styles)) < p)
    idx = np.where(pick)[0]
    return pd.DataFrame({"style_idx": idx, "style_id": styles["style_id"].to_numpy()[idx], "class_name": cname[idx]})


def build_online_catalog(styles, skus, gaps, end) -> pd.DataFrame:
    gap_ids = set(gaps["style_id"])
    cat = skus[["sku_id", "style_id"]].merge(styles[["style_id", "launch_date", "discontinue_date"]], on="style_id")
    end_ts = pd.Timestamp(end)
    active = (cat["launch_date"] <= end_ts) & (cat["discontinue_date"].isna() | (cat["discontinue_date"] > end_ts))
    cat["is_active"] = active
    cat["is_online"] = active & ~cat["style_id"].isin(gap_ids)
    cat["offline_since"] = np.where(cat["style_id"].isin(gap_ids), end_ts - pd.Timedelta(days=89), pd.NaT)
    cat["offline_since"] = pd.to_datetime(cat["offline_since"])
    return cat[["sku_id", "style_id", "is_active", "is_online", "offline_since"]]


def build_shipments(rng, orders, lines, stores, dates) -> tuple[pd.DataFrame, dict]:
    """Shipment lines for online orders, with allocated vs fulfilled units and short picks."""
    pos = lines["order_pos"].to_numpy()
    online = orders["channel"].to_numpy()[pos] == "ONLINE"
    sl = lines.loc[online].copy()
    p = sl["order_pos"].to_numpy()
    sl["order_id"] = orders["order_id"].to_numpy()[p]
    sl["order_date"] = dates[orders["day_idx"].to_numpy()[p]]
    node = sl["fulfillment_node"].to_numpy()
    ftype = sl["fulfillment_type"].to_numpy()
    is_store = node < 900
    hot = rng.choice(stores["store_id"].to_numpy(), size=5, replace=False)
    base = np.where(is_store, 0.03, np.where(ftype == "DROP_SHIP", 0.02, 0.008))
    base = np.where(np.isin(node, hot), 0.11, base)
    cls_mult = sl["class_name"].map(SHORT_PICK_HOT_CLASSES).fillna(1.0).to_numpy()
    short = rng.random(len(sl)) < base * cls_mult
    units = sl["units"].to_numpy()
    partial = short & (units > 1) & (rng.random(len(sl)) < 0.4)
    short_units = np.where(partial, rng.integers(1, np.maximum(units, 2)), np.where(short, units, 0))
    short_units = np.minimum(short_units, units)
    reason = rng.choice(["INVENTORY_NOT_FOUND", "DAMAGED", "LOCATION_MISMATCH", "SYSTEM_ERROR"],
                        size=len(sl), p=[0.68, 0.14, 0.12, 0.06])
    lag = np.where(ftype == "BOPIS", rng.choice([0, 1], len(sl), p=[0.6, 0.4]),
                   np.where(ftype == "DROP_SHIP", rng.integers(2, 6, len(sl)), rng.integers(1, 4, len(sl))))
    out = pd.DataFrame({
        "shipment_line_id": np.arange(1, len(sl) + 1),
        "order_id": sl["order_id"].to_numpy(),
        "line_id": sl["line_id"].to_numpy(),
        "sku_id": sl["sku_id"].to_numpy(),
        "order_date": sl["order_date"].to_numpy(),
        "ship_date": sl["order_date"].to_numpy() + lag.astype("timedelta64[D]"),
        "fulfillment_type": ftype,
        "ship_node": node,
        "allocated_units": units,
        "fulfilled_units": units - short_units,
        "short_units": short_units,
        "short_reason": np.where(short_units > 0, reason, None),
    })
    out["status"] = np.where(out["fulfilled_units"] == 0, "CANCELLED",
                             np.where(out["fulfillment_type"] == "BOPIS", "PICKED_UP", "SHIPPED"))
    truth = {"hot_spot_stores": [int(x) for x in hot], "hot_classes": SHORT_PICK_HOT_CLASSES,
             "base_short_rate_store": 0.03, "hot_spot_rate": 0.11}
    return out, truth


def build_web_traffic(rng, orders, lines, dates) -> pd.DataFrame:
    on = orders[orders["channel"] == "ONLINE"]
    sales = lines.groupby("order_pos")["sales"].sum()
    on = on.assign(sales=sales.reindex(on.index).fillna(0).to_numpy())
    g = on.groupby(["day_idx", "marketing_channel"]).agg(orders=("order_id", "size"), demand_sales=("sales", "sum")).reset_index()
    full = pd.MultiIndex.from_product([range(len(dates)), list(CHANNEL_WEIGHTS)], names=["day_idx", "marketing_channel"])
    g = g.set_index(["day_idx", "marketing_channel"]).reindex(full, fill_value=0).reset_index()
    cvr = g["marketing_channel"].map(CVR).to_numpy() * rng.lognormal(0, 0.08, len(g))
    g["visits"] = np.round(np.maximum(g["orders"], 1) / cvr).astype(int)
    g["date"] = dates[g["day_idx"].to_numpy()]
    g["demand_sales"] = g["demand_sales"].round(2)
    return g[["date", "marketing_channel", "visits", "orders", "demand_sales"]]


def build_inventory(rng, lines, orders, styles, skus, stores, classes, dates, end) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Current on-hand by SKU x location, and weekly on-hand by class (chain)."""
    end_ts = pd.Timestamp(end)
    recent = orders["day_idx"].to_numpy() >= len(dates) - 56
    pos_recent = np.where(recent)[0]
    lr = lines[np.isin(lines["order_pos"].to_numpy(), pos_recent)]
    vel = lr.groupby("sku_id")["units"].sum() / 8.0  # weekly units, chain
    act = skus.merge(styles[["style_id", "class_id", "launch_date", "discontinue_date", "popularity_rank"]], on="style_id")
    act = act[(act["launch_date"] <= end_ts) & (act["discontinue_date"].isna() | (act["discontinue_date"] > end_ts))]
    drop = classes.set_index("class_id")["drop_ship"]
    rows = []
    store_ids = stores.loc[stores["close_date"].isna() | (stores["close_date"] > end_ts), "store_id"].to_numpy()
    store_size = stores.set_index("store_id")["size_tier"].map({"small": 0.6, "medium": 0.8, "large": 0.95})
    v = act["sku_id"].map(vel).fillna(0.05).to_numpy()
    for s in store_ids:
        carry = (rng.random(len(act)) < store_size[s]) & ~drop.reindex(act["class_id"]).to_numpy()
        lam = np.maximum(v / len(store_ids) * 6, 0.3)
        oh = rng.poisson(lam) * carry
        oh[carry & (rng.random(len(act)) < 0.04)] = 0  # stockouts
        rows.append(pd.DataFrame({"sku_id": act["sku_id"].to_numpy()[carry], "location_id": s, "on_hand_units": oh[carry]}))
    for dc in DC_NODES.values():
        oh = rng.poisson(np.maximum(v * 3, 1.0))
        oh[rng.random(len(act)) < 0.03] = 0
        rows.append(pd.DataFrame({"sku_id": act["sku_id"].to_numpy(), "location_id": dc, "on_hand_units": oh}))
    snap = pd.concat(rows, ignore_index=True)
    snap["as_of_date"] = end_ts
    snap["location_type"] = np.where(snap["location_id"] >= 900, "DC", "STORE")

    # Weekly chain on-hand by class: weeks-of-supply around 8 with pre-season build.
    wk = lines.assign(day_idx=orders["day_idx"].to_numpy()[lines["order_pos"].to_numpy()])
    wk["week"] = wk["day_idx"] // 7
    cls_units = wk.groupby(["week", "class_id"])["units"].sum().unstack(fill_value=0)
    fwd = cls_units[::-1].rolling(4, min_periods=1).mean()[::-1]
    wos = rng.normal(8, 1.3, fwd.shape).clip(4, 13)
    inv = (fwd * wos).round().astype(int)
    inv = inv.stack().rename("on_hand_units").reset_index()
    inv["week_end"] = dates[np.minimum(inv["week"] * 7 + 6, len(dates) - 1)]
    return snap, inv[["week_end", "class_id", "on_hand_units"]]


def build_plan(rng, sales_daily: pd.DataFrame, cal: pd.DataFrame, plan_years: list[int]) -> pd.DataFrame:
    """Weekly financial plan by class: last year's actuals x growth target x noise.
    sales_daily columns: date, class_id, channel, sales."""
    s = sales_daily.merge(cal[["date", "fiscal_year", "fiscal_week"]], on="date")
    wk = s.pivot_table(index=["fiscal_year", "fiscal_week", "class_id"], columns="channel", values="sales",
                       aggfunc="sum", fill_value=0).reset_index()
    wk["total"] = wk.get("ONLINE", 0) + wk.get("STORE", 0)
    rows = []
    for fy in plan_years:
        ly = wk[wk["fiscal_year"] == fy - 1]
        if ly.empty:
            continue
        g = 1 + rng.normal(0.04, 0.02, len(ly))
        n = rng.lognormal(0, 0.06, len(ly))
        rows.append(pd.DataFrame({
            "fiscal_year": fy, "fiscal_week": ly["fiscal_week"].to_numpy(), "class_id": ly["class_id"].to_numpy(),
            "plan_total_sales": np.round(ly["total"].to_numpy() * g * n, 2),
            "plan_online_sales": np.round(ly.get("ONLINE", 0) * g * n * 1.05, 2),
        }))
    p = pd.concat(rows, ignore_index=True)
    p["plan_version"] = "FINANCIAL_PLAN"
    return p


def build_site_taxonomy(classes: pd.DataFrame):
    """Browse categories as a DAG: some categories appear under more than one parent."""
    nodes, edges = [], []
    nid = 1
    root = nid
    nodes.append({"category_id": root, "title": "Home", "url_path": "/", "class_id": None})
    nid += 1
    div_ids, dept_ids, cls_ids = {}, {}, {}
    slug = lambda s: s.lower().replace(" & ", "-").replace(" ", "-")  # noqa: E731
    for c in classes.itertuples():
        if c.division_name not in div_ids:
            div_ids[c.division_name] = nid
            nodes.append({"category_id": nid, "title": c.division_name, "url_path": f"/{slug(c.division_name)}", "class_id": None})
            edges.append({"parent_id": root, "child_id": nid})
            nid += 1
        if c.department_name not in dept_ids:
            dept_ids[c.department_name] = nid
            nodes.append({"category_id": nid, "title": c.department_name,
                          "url_path": f"/{slug(c.division_name)}/{slug(c.department_name)}", "class_id": None})
            edges.append({"parent_id": div_ids[c.division_name], "child_id": nid})
            nid += 1
        cls_ids[c.class_name] = nid
        nodes.append({"category_id": nid, "title": c.class_name,
                      "url_path": f"/{slug(c.division_name)}/{slug(c.department_name)}/{slug(c.class_name)}", "class_id": c.class_id})
        edges.append({"parent_id": dept_ids[c.department_name], "child_id": nid})
        nid += 1
    # Cross-listed landing pages (multiple parents).
    for title, kids in [("Gift Shop", ["Candles", "Small Appliances", "Wall Decor", "Cookware", "Socks"]),
                        ("Back to School", ["Kids Tops", "Kids Bottoms", "Kids Sneakers", "Storage"]),
                        ("Backyard", ["Grills", "Patio Furniture", "Outdoor Lighting", "Coolers", "Garden Tools"])]:
        nodes.append({"category_id": nid, "title": title, "url_path": f"/shop/{slug(title)}", "class_id": None})
        edges.append({"parent_id": root, "child_id": nid})
        for k in kids:
            edges.append({"parent_id": nid, "child_id": cls_ids[k]})
        nid += 1
    edges.append({"parent_id": dept_ids["Kitchen"], "child_id": cls_ids["Grill Accessories"]})
    nodes = pd.DataFrame(nodes)
    nodes["class_id"] = nodes["class_id"].astype("Int64")
    nodes["is_active"] = True
    return nodes, pd.DataFrame(edges), cls_ids


def build_category_traffic(rng, nodes, edges, lines, orders, classes, dates) -> pd.DataFrame:
    """Weekly page visits and product clicks per browse category (last 52 weeks)."""
    on = orders["channel"].to_numpy()[lines["order_pos"].to_numpy()] == "ONLINE"
    day = orders["day_idx"].to_numpy()[lines["order_pos"].to_numpy()]
    keep = on & (day >= len(dates) - 364)
    l2 = lines.loc[keep, ["class_id", "sales"]].assign(week=(day[keep] - (len(dates) - 364)) // 7)
    leaf = l2.groupby(["week", "class_id"]).agg(orders=("sales", "size"), sales=("sales", "sum")).reset_index()
    leaf = leaf.merge(nodes[["category_id", "class_id"]].dropna(), on="class_id")
    leaf["visits"] = np.round(leaf["orders"] / 0.035 * rng.lognormal(0, 0.1, len(leaf))).astype(int)
    leaf["product_clicks"] = np.round(leaf["visits"] * rng.uniform(0.35, 0.6, len(leaf))).astype(int)
    frames = [leaf[["week", "category_id", "visits", "product_clicks", "orders", "sales"]]]
    # Parent pages get a share of their children's traffic (browse path), not the sum.
    children = edges.groupby("parent_id")["child_id"].apply(list).to_dict()
    cur = frames[0].set_index(["week", "category_id"])
    parents = [p for p in nodes["category_id"] if p in children]
    for p in sorted(parents, reverse=True):
        sub = cur[cur.index.get_level_values(1).isin(children[p])]
        if sub.empty:
            continue
        agg = sub.groupby(level=0)[["visits", "product_clicks"]].sum()
        agg = (agg * 0.4).round().astype(int)
        agg["orders"], agg["sales"] = 0, 0.0
        agg["category_id"] = p
        agg = agg.reset_index().set_index(["week", "category_id"])
        cur = pd.concat([cur, agg])
    out = cur.groupby(level=[0, 1]).sum().reset_index()
    out["week_end"] = dates[len(dates) - 364 + out["week"].to_numpy() * 7 + 6]
    out["sales"] = out["sales"].round(2)
    return out[["week_end", "category_id", "visits", "product_clicks", "orders", "sales"]]


def _typo(rng, w: str) -> str:
    if len(w) < 5:
        return w + w[-1]
    i = int(rng.integers(1, len(w) - 2))
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]


def build_search_terms(rng, classes, styles, cls_cat_ids, lines, orders, dates):
    """Site search terms (last 90 days) with clicks on landing categories. Truth = intended class."""
    on = orders["channel"].to_numpy()[lines["order_pos"].to_numpy()] == "ONLINE"
    day = orders["day_idx"].to_numpy()[lines["order_pos"].to_numpy()]
    pop = lines.loc[on & (day >= len(dates) - 90)].groupby("class_id").size()
    terms, clicks, truth = [], [], []
    all_cats = list(cls_cat_ids.values())
    tid = 1
    for c in classes.itertuples():
        base = c.noun.lower()
        variants = [base, base + "s", c.class_name.lower(), _typo(rng, base), f"cheap {base}", f"best {base}"]
        top = styles[(styles["class_id"] == c.class_id)].nsmallest(2, "popularity_rank")
        variants += [m.lower() for m in top["model_number"]] + [f"{b.lower()} {base}" for b in top["brand"]]
        vol = max(int(pop.get(c.class_id, 5)), 5)
        for k, term in enumerate(dict.fromkeys(variants)):
            searches = int(vol * rng.uniform(0.2, 1.5) / (1 + k * 0.4)) + 3
            ambiguity = 0.15 if k < 3 else 0.35 if k == 3 else 0.25
            terms.append({"term_id": tid, "search_term": term, "searches": searches})
            truth.append({"search_term": term, "class_name": c.class_name})
            n_click = int(searches * rng.uniform(0.4, 0.7))
            right = int(n_click * (1 - ambiguity))
            clicks.append({"term_id": tid, "category_id": cls_cat_ids[c.class_name], "clicks": right,
                           "orders": int(right * rng.uniform(0.04, 0.09))})
            others = rng.choice(all_cats, size=2, replace=False)
            for o in others:
                if o != cls_cat_ids[c.class_name]:
                    x = (n_click - right) // 2
                    clicks.append({"term_id": tid, "category_id": int(o), "clicks": x, "orders": int(x * 0.02)})
            tid += 1
    # Ambiguous gift-style queries with no single right answer.
    for term, kids in [("gift for dad", ["Grills", "Mens Boots", "Small Appliances"]),
                       ("housewarming gift", ["Candles", "Wall Decor", "Cookware"]),
                       ("summer party", ["Coolers", "Outdoor Lighting", "Grill Accessories"])]:
        terms.append({"term_id": tid, "search_term": term, "searches": int(rng.integers(300, 900))})
        truth.append({"search_term": term, "class_name": None, "acceptable": kids})
        for k in kids:
            x = int(rng.integers(40, 160))
            clicks.append({"term_id": tid, "category_id": cls_cat_ids[k], "clicks": x, "orders": int(x * 0.05)})
        tid += 1
    return pd.DataFrame(terms), pd.DataFrame(clicks), truth


_ = (timedelta, REGIONS, COMPLEMENTS)
