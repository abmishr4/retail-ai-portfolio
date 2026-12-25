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

from . import catalog, evaluation, mining, qa, scoring
from .engine import Recommender

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def out_dir() -> Path:
    return db.artifacts_dir() / "also-bought"


def build(con, cat: pd.DataFrame, end, cfg: dict):
    """Pairs and recommendations using orders up to `end`."""
    m = cfg["mining"]
    start = (pd.Timestamp(end) - pd.DateOffset(years=m["history_years"])).date()
    raw, class_pairs = mining.mine(con, start, end, m["max_basket_styles"], m["min_co_count"])
    pairs = scoring.score_pairs(raw, class_pairs, cat["class_id"], cfg["scoring"])
    engine = Recommender(cat, pairs, class_pairs, cfg)
    anchors = cat[catalog.eligible_mask(cat)]["style_id"].tolist()
    recs, filtered = engine.run(anchors)
    return pairs, recs, filtered, anchors, engine


def run() -> None:
    cfg = load_config()
    con = db.connect()
    as_of = db.as_of_date()
    cat = catalog.load(con)

    cutoff = as_of - timedelta(days=cfg["evaluation"]["holdout_days"])
    _, past_recs, _, _, past_engine = build(con, catalog.load(con, as_of=cutoff), cutoff, cfg)
    holdout = evaluation.holdout_hit_rate(con, past_recs, past_engine.best_overall, cutoff, as_of,
                                          cfg["rules"]["n_recs"])

    pairs, recs, filtered, anchors, _ = build(con, cat, as_of, cfg)
    checks = qa.run_checks(recs, cat, anchors, cfg)
    if not all(checks.values()):
        raise RuntimeError(f"QA failed, nothing published: {[k for k, ok in checks.items() if not ok]}")

    run_id = f"{as_of:%Y%m%d}-{uuid.uuid4().hex[:8]}"
    metrics = {
        "run_id": run_id,
        "as_of_date": as_of.isoformat(),
        "anchors": len(anchors),
        "coverage": round(recs["anchor_style_id"].nunique() / len(anchors), 4),
        "pairs_scored": int(len(pairs)),
        "rows": int(len(recs)),
        "strategy_mix": {k: int(v) for k, v in recs["strategy"].value_counts().items()},
        "price_relaxed_rows": int(recs["price_relaxed"].sum()),
        "blocked_by_rule": {k: int(v) for k, v in filtered["blocked_by"].value_counts().items()},
        "holdout": holdout,
        "qa": checks,
    }
    publish(out_dir(), {"pairs": pairs, "recs": recs, "filtered": filtered}, metrics)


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
