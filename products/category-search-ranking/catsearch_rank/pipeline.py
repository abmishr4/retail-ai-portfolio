"""Batch job: rank tiles, route search terms, audit, check, publish the JSON feeds."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import yaml

from retail_core import db

from . import audit, qa, ranking, signals
from .lock import run_lock
from .routing import Router
from .shop import sales_after_search
from .taxonomy import Taxonomy

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def out_dir() -> Path:
    return db.artifacts_dir() / "category-search"


def build(cfg: dict) -> tuple[Taxonomy, dict, list[dict]]:
    """(taxonomy, tiles by parent, routed search terms) without publishing anything."""
    as_of = db.as_of_date()
    tax = Taxonomy.load()
    if tax.has_cycle():
        raise RuntimeError("The category graph has a cycle")
    sig = signals.build(tax, as_of, cfg["ranking"]["window_weeks"])
    tiles = ranking.rank_tiles(tax, sig, cfg["ranking"])
    router = Router.load(tax, cfg["routing"])
    terms = db.query("select search_term, searches from dim_search_term order by searches desc, search_term")
    destinations = [{**router.route(r.search_term), "searches": int(r.searches)} for r in terms.itertuples()]
    return tax, tiles, destinations


def run() -> None:
    cfg = load_config()
    target = out_dir()
    with run_lock(target / ".lock", cfg["lock"]["stale_after_minutes"]):
        as_of = db.as_of_date()
        tax, tiles, destinations = build(cfg)
        seasons = dict(db.query("select class_id, season_profile from dim_class").itertuples(index=False))
        review = audit.audit(tax, tiles, seasons, as_of, cfg["audit"])
        checks = qa.run_checks(tax, tiles, destinations)
        if not all(checks.values()):
            raise RuntimeError(f"QA failed, nothing published: {[k for k, ok in checks.items() if not ok]}")

        run_id = f"{as_of:%Y%m%d}-{uuid.uuid4().hex[:8]}"
        labels = [d["label"] for d in destinations]
        searches = sum(d["searches"] for d in destinations)
        metrics = {
            "run_id": run_id, "as_of_date": as_of.isoformat(),
            "categories": len(tax.nodes), "parent_pages": len(tiles),
            "multi_parent_categories": sum(len(p) > 1 for p in tax.parents.values()),
            "search_terms": len(destinations),
            "labels": {k: labels.count(k) for k in ("redirect", "suggest", "no_action")},
            "redirected_search_share": round(
                sum(d["searches"] for d in destinations if d["label"] == "redirect") / searches, 4),
            "after_search": sales_after_search(tax),
            "qa": checks, "warnings": qa.warnings(tiles), "audit": review,
        }
        publish(target, {"category_tiles.json": {"run_id": run_id, "tiles": tiles},
                         "search_destinations.json": {"run_id": run_id, "terms": destinations},
                         "metrics.json": metrics})


def publish(target: Path, documents: dict) -> None:
    """Write each feed beside its destination, then swap, so readers never see half a file."""
    staged = []
    for name, doc in documents.items():
        tmp = target / f".{name}.tmp"
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        staged.append((tmp, target / name))
    for tmp, final in staged:
        tmp.replace(final)
