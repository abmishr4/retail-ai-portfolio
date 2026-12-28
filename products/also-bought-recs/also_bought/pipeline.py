"""Batch job: mine pairs, apply rules, check, then publish to artifacts/also-bought/."""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yaml

from retail_core import db

from . import basket, catalog, evaluation, mining, qa, scoring
from .engine import Recommender

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def out_dir() -> Path:
    return db.artifacts_dir() / "also-bought"


def train(con, cat: pd.DataFrame, end, cfg: dict, channels: list[str] | None = None):
    """Scored pairs and class pairs using orders up to `end`, from the configured channels by default."""
    m = cfg["mining"]
    start = (pd.Timestamp(end) - pd.DateOffset(years=m["history_years"])).date()
    raw, class_pairs = mining.mine(con, start, end, m["max_basket_styles"], m["min_co_count"],
                                   channels or m["channels"])
    pairs = scoring.score_pairs(raw, class_pairs, cat["class_id"], cfg["scoring"])
    return pairs, class_pairs


def build(con, cat, end, cfg):
    pairs, class_pairs = train(con, cat, end, cfg)
    engine = Recommender(cat, pairs, class_pairs, cfg)
    anchors = cat[catalog.eligible_mask(cat)]["style_id"].tolist()
    recs, filtered = engine.run(anchors)
    return pairs, recs, filtered, anchors, engine


def ranking_example(pairs: pd.DataFrame, recs: pd.DataFrame, cat: pd.DataFrame, ids: dict) -> dict:
    """Why one add-on ranks above another: how often each sells with the anchor, and how often it sells anyway."""
    anchor = ids["anchor"]
    evidence = pairs[pairs["anchor_style_id"] == anchor].set_index("rec_style_id")
    ranks = recs[recs["anchor_style_id"] == anchor].set_index("rec_style_id")["rank"]

    def product(style_id: int) -> dict:
        item = cat.loc[style_id]
        return {"style_id": style_id, "name": item["style_name"], "class_name": item["class_name"],
                "price": float(item["list_price"])}

    def add_on(style_id: int) -> dict:
        e = evidence.loc[style_id]
        return {**product(style_id), "co_count": int(e["co_count"]), "rate": float(e["confidence"]),
                "overall_rate": float(e["confidence"] / e["lift"]), "lift": float(e["lift"]),
                "rank": int(ranks[style_id]) if style_id in ranks.index else None}

    picked = evidence.loc[ids["picked"]]
    return {"anchor": {**product(anchor), "orders": round(picked["co_count"] / picked["confidence"])},
            "picked": add_on(ids["picked"]), "popular": add_on(ids["popular"])}


def run() -> None:
    cfg = load_config()
    con = db.connect()
    as_of = db.as_of_date()
    cat = catalog.load(con)

    cutoff = as_of - timedelta(days=cfg["evaluation"]["holdout_days"])
    earlier = cutoff - timedelta(days=cfg["evaluation"]["holdout_days"])
    validation = []
    early_cat = catalog.load(con, as_of=earlier)
    early_pairs, classes = train(con, early_cat, earlier, cfg)
    for threshold in cfg["evaluation"]["lift_thresholds"]:
        cfg["scoring"]["min_lift"] = threshold
        engine = Recommender(early_cat, early_pairs, classes, cfg)
        trial, _ = engine.run(engine.best_overall)
        rates = evaluation.holdout_hit_rate(con, trial, engine.best_overall, earlier, cutoff,
                                            cfg["rules"]["n_recs"])
        validation.append({"min_lift": threshold, **rates})
    winner = max(validation, key=lambda x: (x["hit_rate_at_n"], x["min_lift"]))
    cfg["scoring"]["min_lift"] = winner["min_lift"]

    _, past_recs, _, _, past_engine = build(con, catalog.load(con, as_of=cutoff), cutoff, cfg)
    holdout = evaluation.holdout_hit_rate(con, past_recs, past_engine.best_overall, cutoff, as_of,
                                          cfg["rules"]["n_recs"])

    pairs, recs, filtered, anchors, _ = build(con, cat, as_of, cfg)
    stats = basket.measure(con, recs, cat)
    example = ranking_example(pairs, recs, cat, cfg["example"])
    # Mined last: it replaces the basket table that the measures above read.
    feed, _ = train(con, cat, as_of, cfg, cfg["mining"]["feed_channels"])
    checks = qa.run_checks(recs, cat, anchors, cfg)
    if not all(checks.values()):
        raise RuntimeError(f"QA failed, nothing published: {[k for k, ok in checks.items() if not ok]}")

    run_id = f"{as_of:%Y%m%d}-{uuid.uuid4().hex[:8]}"
    metrics = {
        "run_id": run_id,
        "as_of_date": as_of.isoformat(),
        "anchors": len(anchors),
        "coverage": round(recs["anchor_style_id"].nunique() / len(anchors), 4),
        "channels": cfg["mining"]["channels"],
        "pairs_scored": int(len(pairs)),
        "feed_channels": cfg["mining"]["feed_channels"],
        "feed_pairs": int(len(feed)),
        "example": example,
        "rows": int(len(recs)),
        "strategy_mix": {k: int(v) for k, v in recs["strategy"].value_counts().items()},
        "price_relaxed_rows": int(recs["price_relaxed"].sum()),
        "blocked_by_rule": {k: int(v) for k, v in filtered["blocked_by"].value_counts().items()},
        "previous": cfg["previous"],
        "validation": validation,
        "min_lift": winner["min_lift"],
        "basket_method": "within_product",
        "basket": stats.pop("overall"),
        "bundle_anchors": len(stats),
        "n_recs": cfg["rules"]["n_recs"],
        "holdout": holdout,
        "qa": checks,
    }
    baskets = pd.DataFrame.from_dict(stats, orient="index").rename_axis("anchor").reset_index()
    publish(out_dir(), {"pairs": feed, "recs": recs, "filtered": filtered, "basket": baskets}, metrics)


def publish(target: Path, tables: dict[str, pd.DataFrame], metrics: dict) -> None:
    """Write everything to a staging folder first, then swap files in one by one."""
    staging = target / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name, df in tables.items():
        df.to_parquet(staging / f"{name}.parquet", index=False)
    (staging / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for f in staging.iterdir():
        f.replace(target / f.name)
    staging.rmdir()
