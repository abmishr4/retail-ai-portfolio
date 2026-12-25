"""Score a published run against the patterns planted in the synthetic data.

This is evaluation code: it is the only part of the product that reads
ground_truth.json, and nothing at run time imports it.

    python -m also_bought.planted      # writes artifacts/also-bought/planted_eval.json
"""
from __future__ import annotations

import json

import pandas as pd

from retail_core import db

from . import catalog
from .pipeline import load_config, out_dir
from .rules import is_near_duplicate


def evaluate(recs: pd.DataFrame, cat: pd.DataFrame, truth: dict, ceiling_ratio: float) -> dict:
    items = cat.to_dict("index")
    sellable = set(cat[catalog.eligible_mask(cat)]["style_id"])
    top = {a: set(g["rec_style_id"]) for a, g in recs.groupby("anchor_style_id")}

    hits = total = 0
    for pair in truth["style_partners"]:
        a, b = pair["style_id"], pair["partner_style_id"]
        if a not in sellable or b not in sellable or is_near_duplicate(items[a], items[b]):
            continue
        if items[b]["list_price"] > ceiling_ratio * items[a]["list_price"]:
            continue
        total += 1
        hits += b in top.get(a, ())

    complements = truth["class_complements"]
    covered = [any(items[b]["class_name"] in complements[items[a]["class_name"]] for b in top.get(a, ()))
               for a in sellable if items[a]["class_name"] in complements]
    return {
        "partner_recall": round(hits / total, 4), "partner_pairs": total, "partner_threshold": 0.70,
        "complement_coverage": round(sum(covered) / len(covered), 4), "complement_anchors": len(covered),
        "complement_threshold": 0.80,
    }


def main() -> None:
    truth = json.loads((db.data_dir() / "ground_truth.json").read_text(encoding="utf-8"))
    recs = pd.read_parquet(out_dir() / "recs.parquet")
    result = evaluate(recs, catalog.load(), truth, load_config()["rules"]["price_ceiling_ratio"])
    result["run_id"] = json.loads((out_dir() / "metrics.json").read_text())["run_id"]
    (out_dir() / "planted_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
