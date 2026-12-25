"""Weekly batch: score active members, backtest, then publish to artifacts/next-purchase/."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pandas as pd
import yaml

from retail_core import db

from . import backtest, engine, opportunity, pairs, real_opportunity

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def out_dir() -> Path:
    return db.artifacts_dir() / "next-purchase"


def load_pairs(cfg: dict) -> tuple[pd.DataFrame, str]:
    """The also-bought pair graph if it has been published, otherwise a minimal one."""
    path = db.artifacts_dir() / "also-bought" / "pairs.parquet"
    if path.exists():
        return pd.read_parquet(path), "also-bought"
    return pairs.mine(db.connect(), db.as_of_date(), cfg["complement"]["min_co_count"]), "built-in"


def sample_members(run: engine.Run, n: int = 20) -> list[dict]:
    """A few members who show off different intents, picked deterministically."""
    recs, members = run.recs, run.customers.set_index("customer_id")
    counts = recs.groupby(["customer_id", "intent"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["buy_again", "complement", "upgrade", "discover"], fill_value=0)
    info = counts.join(members[["frequency", "divisions", "recency_days"]])
    info = info[info["frequency"].between(5, 60) & (info["recency_days"] <= 45)]
    picks: dict[int, str] = {}
    for label, frame in [
        ("Replenisher", info.sort_values(["buy_again", "complement"], ascending=False, kind="stable")),
        ("Upgrader", info[info["upgrade"] > 0].sort_values(["upgrade", "buy_again", "complement"],
                                                           ascending=False, kind="stable")),
        ("Multi-division", info.sort_values(["divisions", "complement", "frequency"], ascending=False, kind="stable")),
        ("All intents", info.assign(k=(info[counts.columns] > 0).sum(axis=1)).sort_values(
            ["k", "frequency"], ascending=False, kind="stable")),
    ]:
        for cid in [c for c in frame.index if c not in picks][: n // 4]:
            picks[int(cid)] = label
    return [{"customer_id": c, "label": label} for c, label in picks.items()]


def run() -> None:
    cfg = load_config()
    as_of = db.as_of_date()
    graph, graph_source = load_pairs(cfg)
    result = backtest.run(as_of, cfg)
    live = engine.score(as_of, cfg, graph)

    recs = live.recs
    checks = {
        "no_duplicates_per_member": not recs.duplicated(["customer_id", "style_id"]).any(),
        "within_top_n": bool(recs["rank"].max() <= cfg["output"]["top_n"]),
        "no_blocked_pairs_shown": recs.merge(live.blocked, on=["customer_id", "style_id", "intent"]).empty,
    }
    if not all(checks.values()):
        raise RuntimeError(f"QA failed, nothing published: {[k for k, ok in checks.items() if not ok]}")

    metrics = {
        "run_id": f"{as_of:%Y%m%d}-{uuid.uuid4().hex[:8]}",
        "as_of_date": as_of.isoformat(),
        "members": int(recs["customer_id"].nunique()),
        "rows": int(len(recs)),
        "pair_graph": graph_source,
        "intent_mix": {k: int(v) for k, v in recs["intent"].value_counts().items()},
        "blocked_by_reason": {k: int(v) for k, v in live.blocked["blocked_by"].value_counts().items()},
        "backtest": result,
        "qa": checks,
    }
    publish(out_dir(), {"recs": recs, "blocked": live.blocked, "customers": live.customers},
            {"metrics": metrics, "sample": sample_members(live), "opportunity": opportunity.size(as_of, cfg["opportunity"]),
             "real": real_opportunity.size(cfg["opportunity"])})


def publish(target: Path, tables: dict[str, pd.DataFrame], documents: dict) -> None:
    """Stage everything, then swap files into place."""
    staging = target / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name, df in tables.items():
        # Sorted by member with small row groups, so the API can read one member cheaply.
        df.to_parquet(staging / f"{name}.parquet", index=False, row_group_size=20_000)
    for name, doc in documents.items():
        (staging / f"{name}.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    for f in staging.iterdir():
        f.replace(target / f.name)
    staging.rmdir()
