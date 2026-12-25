"""Score the engine against the customer journeys planted in the synthetic data.

Evaluation code: the only part of the product that reads ground_truth.json, and
nothing at run time imports it.

    python -m next_purchase.planted      # writes artifacts/next-purchase/planted_eval.json
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd

from retail_core import db

from . import engine, pairs
from .pipeline import load_config, out_dir


def replenishment_recall(recs: pd.DataFrame, truth: list[dict], sellable: set[int]) -> dict:
    """Of the planted replenishers in scope, how many see their item as a buy-again rec?"""
    want = pd.DataFrame(truth)[["customer_id", "style_id"]].drop_duplicates()
    want = want[want["customer_id"].isin(recs["customer_id"]) & want["style_id"].isin(sellable)]
    got = want.merge(recs[recs["intent"] == "buy_again"], on=["customer_id", "style_id"])
    return {"replenishment_recall": round(len(got) / len(want), 4), "replenishment_cases": int(len(want)),
            "replenishment_threshold": 0.80}


def upgrade_cases(truth: list[dict]) -> pd.DataFrame:
    """Attach the actual first-purchase date to each planted upgrade journey."""
    cases = pd.DataFrame(truth)
    bought = db.query("select customer_id, style_id, order_date from fact_order_lines where customer_id is not null")
    first = bought.groupby(["customer_id", "style_id"], as_index=False)["order_date"].min()
    cases = cases.merge(first.rename(columns={"style_id": "first_style_id", "order_date": "d0"}),
                        on=["customer_id", "first_style_id"])
    cases["d0"] = pd.to_datetime(cases["d0"])
    cases["d1"] = cases["d0"] + pd.to_timedelta(cases["days_between"], unit="D")
    return cases


def upgrade_recall(cfg: dict, truth: list[dict], cutoffs: list[date]) -> dict:
    """Replay the engine at `cutoffs`; each case is judged once, at the cutoff nearest its midpoint.

    Some journeys are left alone on purpose: a second grill, or a step up days after buying. `upgrade_recall`
    judges the journeys the rules allow; `upgrade_recall_all` keeps every journey, so the cost stays visible.
    """
    cases = upgrade_cases(truth)
    cases["cutoff"] = None
    midpoint = cases["d0"] + (cases["d1"] - cases["d0"]) / 2
    distance = pd.Series(pd.Timedelta.max, index=cases.index)
    for c in cutoffs:
        ts = pd.Timestamp(c)
        inside = (cases["d0"] <= ts) & (ts < cases["d1"]) & ((midpoint - ts).abs() < distance)
        cases.loc[inside, "cutoff"] = c
        distance[inside] = (midpoint - ts).abs()[inside]
    product = db.query("select distinct style_id, class_name, tier from dim_product")

    judged = []
    con = db.connect()
    for cutoff, group in cases.dropna(subset=["cutoff"]).groupby("cutoff"):
        graph = pairs.mine(con, cutoff, cfg["complement"]["min_co_count"])
        run = engine.score(cutoff, cfg, graph, customers=group["customer_id"].unique().tolist())
        up = run.recs[run.recs["intent"] == "upgrade"].merge(product, on="style_id")
        found = up[up["tier"] != "good"][["customer_id", "class_name"]].drop_duplicates().assign(found=True)
        scored = group[group["customer_id"].isin(run.recs["customer_id"])]
        judged.append(scored.merge(found, on=["customer_id", "class_name"], how="left"))
    all_cases = pd.concat(judged)
    hit = all_cases["found"].eq(True)
    waited = (pd.to_datetime(all_cases["cutoff"]) - all_cases["d0"]).dt.days >= cfg["upgrade"]["min_days"]
    allowed = waited & ~all_cases["class_name"].isin(cfg["gate"]["one_is_enough"]["classes"])
    return {"upgrade_recall": round(hit[allowed].mean(), 4), "upgrade_cases": int(allowed.sum()), "upgrade_threshold": 0.60,
            "upgrade_recall_all": round(hit.mean(), 4), "upgrade_cases_all": len(all_cases)}


def every_n_days(step: int, start: date = date(2023, 3, 15)) -> list[date]:
    out = [start]
    while out[-1] + timedelta(days=step) < db.as_of_date():
        out.append(out[-1] + timedelta(days=step))
    return out


def main() -> None:
    cfg = load_config()
    truth = json.loads((db.data_dir() / "ground_truth.json").read_text(encoding="utf-8"))
    recs = pd.read_parquet(out_dir() / "recs.parquet")
    online = db.query("select style_id from dim_online_catalog group by style_id having bool_or(is_online)")
    result = {**replenishment_recall(recs, truth["replenishment"], set(online["style_id"])),
              **upgrade_recall(cfg, truth["upgrades"], every_n_days(45))}
    (out_dir() / "planted_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
