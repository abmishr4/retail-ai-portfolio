"""Score search routing against the intended classes planted in the synthetic data.

Evaluation code: the only part of the product that reads ground_truth.json, and
nothing at run time imports it.

    python -m catsearch_rank.planted    # writes artifacts/category-search/planted_eval.json
"""
from __future__ import annotations

import json

from retail_core import db

from .pipeline import out_dir


def evaluate(destinations: list[dict], truth: list[dict], class_names: dict[str, int],
             leaf_class: dict[int, int]) -> dict:
    routed = {d["term"]: d for d in destinations}
    clear = [t for t in truth if t["class_name"]]
    correct = sum(1 for t in clear
                  if routed[t["search_term"]]["destination"]
                  and leaf_class.get(routed[t["search_term"]]["destination"]["category_id"]) == class_names[t["class_name"]])
    ambiguous = {t["search_term"]: routed[t["search_term"]]["label"] for t in truth if not t["class_name"]}
    return {"top1_accuracy": round(correct / len(clear), 4), "terms": len(clear), "accuracy_threshold": 0.85,
            "ambiguous_labels": ambiguous}


def context() -> tuple[dict[str, int], dict[int, int]]:
    names = dict(db.query("select class_name, class_id from dim_class").itertuples(index=False))
    leaves = db.query("select category_id, class_id from dim_site_category where class_id is not null")
    return names, dict(leaves.itertuples(index=False))


def main() -> None:
    truth = json.loads((db.data_dir() / "ground_truth.json").read_text(encoding="utf-8"))["search_terms"]
    destinations = json.loads((out_dir() / "search_destinations.json").read_text(encoding="utf-8"))["terms"]
    result = evaluate(destinations, truth, *context())
    (out_dir() / "planted_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
