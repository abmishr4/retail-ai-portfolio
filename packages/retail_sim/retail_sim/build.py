"""Build the full synthetic dataset and write it as parquet + ground_truth.json."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import catalog, derived, events
from .calendar import build_calendar, fiscal_year_of
from .config import SimConfig
from .orders import OrderGenerator, pick_partners


def _write(df: pd.DataFrame, path: Path) -> None:
    """Write parquet with calendar columns as DATE (not TIMESTAMP) so SQL date math is natural."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    fields = []
    for f in table.schema:
        fields.append(pa.field(f.name, pa.date32()) if pa.types.is_timestamp(f.type) else f)
    pq.write_table(table.cast(pa.schema(fields)), path, compression="zstd")


def build(cfg: SimConfig, out_dir: str | Path, verbose: bool = True) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    log = (lambda m: print(f"[{time.time() - t0:5.1f}s] {m}", flush=True)) if verbose else (lambda m: None)

    cal = build_calendar(fiscal_year_of(cfg.start), fiscal_year_of(cfg.end) + 1)
    classes = catalog.build_classes()
    styles, skus = catalog.build_products(rng, classes, cfg.start, cfg.end)
    stores = catalog.build_stores(rng, cfg.n_stores, cfg.start, cfg.end)
    customers = catalog.build_customers(rng, cfg.n_customers, stores, cfg.start)
    ext = events.build_external_events(rng, cfg.start, cfg.end)
    promos = events.build_promotions(rng, classes, cfg.start, cfg.end)
    gaps = derived.pick_online_gaps(rng, styles, classes)
    partners = pick_partners(rng, styles, classes)
    log(f"catalog: {len(classes)} classes, {len(styles)} styles, {len(skus)} SKUs, {len(stores)} stores, {len(customers)} customers")

    gen = OrderGenerator(cfg, rng, cal, classes, styles, skus, stores, customers, ext, promos, gaps)
    orders, lines, journey_truth = gen.generate(partners)
    dates = gen.dates.to_numpy()
    log(f"orders: {len(orders):,} orders, {len(lines):,} lines")

    # ---- publishable order tables
    st_ids = stores["store_id"].to_numpy()
    cust_ids = customers["customer_id"].to_numpy()
    ci = orders["customer_idx"].to_numpy()
    si = orders["store_idx"].to_numpy()
    orders["order_date"] = dates[orders["day_idx"].to_numpy()]
    orders["store_id"] = pd.array(np.where(si >= 0, st_ids[np.maximum(si, 0)], 0), dtype="Int64")
    orders.loc[si < 0, "store_id"] = pd.NA
    orders["customer_id"] = pd.array(np.where(ci >= 0, cust_ids[np.maximum(ci, 0)], 0), dtype="Int64")
    orders.loc[ci < 0, "customer_id"] = pd.NA

    lines["line_id"] = np.arange(1, len(lines) + 1)
    p = lines["order_pos"].to_numpy()
    lines["order_id"] = orders["order_id"].to_numpy()[p]
    lines["style_id"] = styles["style_id"].to_numpy()[lines["style_idx"].to_numpy()]
    lines["class_id"] = styles["class_id"].to_numpy()[lines["style_idx"].to_numpy()]
    lines["class_name"] = lines["class_id"].map(classes.set_index("class_id")["class_name"])
    for c in ("order_date", "channel"):
        lines[c] = orders[c].to_numpy()[p]
    for c in ("store_id", "customer_id"):
        lines[c] = orders[c].iloc[p].reset_index(drop=True).astype("Int64")

    fact_orders = orders[["order_id", "order_date", "channel", "store_id", "customer_id",
                          "marketing_channel", "fulfillment_type", "fulfillment_node"]]
    fact_lines = lines[["line_id", "order_id", "order_date", "channel", "store_id", "customer_id", "sku_id",
                        "style_id", "class_id", "units", "list_price", "unit_price", "unit_cost", "sales", "cost",
                        "price_type", "fulfillment_type", "fulfillment_node"]]

    # ---- derived tables
    ships, ship_truth = derived.build_shipments(rng, orders, lines, stores, dates)
    traffic = derived.build_web_traffic(rng, orders, lines, dates)
    inv_snap, inv_weekly = derived.build_inventory(rng, lines, orders, styles, skus, stores, classes, dates, cfg.end)
    online_cat = derived.build_online_catalog(styles, skus, gaps, cfg.end)
    sales_daily = lines.groupby(["order_date", "class_id", "channel"])["sales"].sum().reset_index().rename(columns={"order_date": "date"})
    plan = derived.build_plan(rng, sales_daily, cal, [fiscal_year_of(cfg.end) - 1, fiscal_year_of(cfg.end)])
    nodes, edges, cls_cat = derived.build_site_taxonomy(classes)
    cat_traffic = derived.build_category_traffic(rng, nodes, edges, lines, orders, classes, dates)
    terms, term_clicks, term_truth = derived.build_search_terms(rng, classes, styles, cls_cat, lines, orders, dates)
    log("derived tables built")

    # ---- customers: signup = before first purchase
    first = fact_orders.dropna(subset=["customer_id"]).groupby("customer_id")["order_date"].min()
    cu = customers.drop(columns=["activity_weight"]).copy()
    fd = cu["customer_id"].map(first)
    lead = pd.to_timedelta(rng.integers(0, 400, len(cu)), unit="D")
    cu["signup_date"] = (fd.fillna(pd.Timestamp(cfg.end)) - lead).clip(upper=pd.Timestamp(cfg.end))

    dim_product = (skus.merge(styles, on="style_id").merge(
        classes[["class_id", "class_name", "department_id", "department_name", "division_id", "division_name",
                 "season_profile", "drop_ship"]], on="class_id"))
    dim_product = dim_product.drop(columns=["evergreen", "popularity_rank"])
    dim_class = classes.drop(columns=["noun", "cost_ratio"])

    tables = {
        "dim_calendar": cal, "dim_store": stores, "dim_customer": cu, "dim_product": dim_product,
        "dim_class": dim_class, "dim_promotion": promos, "fact_orders": fact_orders, "fact_order_lines": fact_lines,
        "fact_shipment_lines": ships, "fact_web_traffic": traffic, "fact_inventory_snapshot": inv_snap,
        "fact_inventory_weekly": inv_weekly, "dim_online_catalog": online_cat, "fact_plan": plan,
        "dim_site_category": nodes, "dim_site_category_edge": edges, "fact_category_traffic": cat_traffic,
        "dim_search_term": terms, "fact_search_clicks": term_clicks,
    }
    for name, df in tables.items():
        _write(df, out / f"{name}.parquet")
    (out / "external_events.json").write_text(json.dumps(ext, indent=1))

    sid = styles["style_id"].to_numpy()
    truth = {
        "description": "Patterns deliberately planted in the synthetic data. Demos are evaluated on recovering them.",
        "as_of_date": cfg.end.isoformat(),
        "promo_elasticity": "During a class promotion the class weight in the daily mix is multiplied by 1 + 2.2 x discount (dim_promotion.planted_lift). Measured unit lift is slightly lower (about 1.23 at 15% off, 1.52 at 30% off) because the mix is renormalized.",
        "class_complements": catalog.COMPLEMENTS,
        "style_partners": [{"style_id": int(sid[a]), "partner_style_id": int(sid[b])} for a, b in partners.items()],
        "replenishment": [{**r, "style_id": int(sid[r.pop("style_idx")])} for r in journey_truth["replenishment"]],
        "upgrades": [{"customer_id": u["customer_id"], "class_name": u["class_name"],
                      "first_style_id": int(sid[u["first_style_idx"]]), "upgrade_style_id": int(sid[u["upgrade_style_idx"]]),
                      "days_between": u["days_between"]} for u in journey_truth["upgrades"]],
        "online_assortment_gaps": {"gap_start": (cfg.end - timedelta(days=89)).isoformat(),
                                   "style_ids": [int(x) for x in gaps["style_id"]],
                                   "heavy_classes": derived.GAP_HEAVY_CLASSES},
        "short_picks": ship_truth,
        "yoy_driver": {
            "window_start": (cfg.end - timedelta(days=cfg.driver_window_days - 1)).isoformat(),
            "window_end": cfg.end.isoformat(),
            "effects": [
                "Online Small Appliances demand cut to 72% of normal",
                "Small Appliances coupon rate raised to 35% (average selling price falls: trade-down)",
                "Email marketing traffic cut to 60% of normal, lowering online orders overall",
            ],
        },
        "cold_snap": {"start": f"{cfg.end.year}-11-02", "days": 14, "regions": ["Midwest", "Northeast"],
                      "classes": ["Jackets", "Fleece", "Kids Outerwear", "Womens Boots", "Mens Boots"], "class_mult": 1.6},
        "search_terms": term_truth,
        "config": {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in asdict(cfg).items()},
    }
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=1, default=str))
    manifest = {n: len(df) for n, df in tables.items()}
    (out / "manifest.json").write_text(json.dumps({"rows": manifest, "as_of_date": cfg.end.isoformat(),
                                                   "seed": cfg.seed, "scale": cfg.scale}, indent=1))
    log(f"wrote {len(tables)} tables to {out}")
    return manifest
