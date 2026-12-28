"""Which requested scenarios the frozen retailer can carry, with a real example SKU for each. Diagnostic only.

Support: A existing data, B compatible reconstruction, C needs a separate evaluation simulation, D needs a change to
the shared retailer.

Designation, which is about belief rather than mechanics:
  credible        read from the frozen tables
  demonstration   generated without contradicting them, but invented: fit to show a report working, not to draw conclusions
  contradicted    proposed, and refused by the frozen orders or sales every time
  deferred        the contract supports it, the frozen sales don't: left to the separate evaluation, whatever survived here
"""
from __future__ import annotations

import pandas as pd

from .contracts import OBSERVED, SIMULATED
from .events import offline_episodes
from .source import Sources

STRONG, AMPLE_DAYS, THIN_DAYS = .9, 42, 14     # top tenth of sellers; days of store stock at the recent pace
DESIGNATIONS = ("credible", "demonstration", "contradicted", "deferred")
COLUMNS = ("number", "scenario", "support", "designation", "provenance", "proposed", "contradicted", "skus", "credible_skus", "example_sku")


def scenario_coverage(history, src: Sources) -> pd.DataFrame:
    """One row per scenario, counted in SKUs. `proposed` and `contradicted` are empty where nothing is proposed at random."""
    inv, log, r = history.inventory, history.outage_log, history.ranging
    now = inv[inv["business_date"] == src.as_of].set_index("sku_id")
    month = inv[inv["business_date"] > src.as_of - pd.Timedelta(days=28)]
    pace = (month["store_sales_units"] + month["store_fulfilled_units"]).groupby(month["sku_id"]).sum() / 28
    pace = pace.reindex(now.index).fillna(0)
    product = src.products.set_index("sku_id")
    vendor = product["drop_ship"].reindex(now.index)
    strong, cover = (pace >= pace[~vendor].quantile(STRONG)) & ~vendor, now["store_on_hand_units"] / pace.where(pace > 0)
    gaps = offline_episodes(history.horizon_catalog, src.as_of)
    gaps["style"] = gaps["sku_id"].map(product["style_id"])
    partial = gaps[gaps.groupby(["style", "start"])["sku_id"].transform("size") < gaps["style"].map(product.groupby("style_id").size())]
    stage = history.onboarding[history.onboarding["effective_to"].isna()].set_index("sku_id")["stage"]
    pattern = pd.DataFrame({"pattern": r.pattern, "outcome": r.outcome}, src.products["sku_id"])

    def ids(mask):
        return mask.index[mask.fillna(False).astype(bool)]

    def moved(name):
        x = pattern[(pattern["pattern"] == name) & (pattern["outcome"] != "not proposed")]
        applied = x if r.method == "pattern" else x[x["outcome"] == "compatible"]     # "pattern" applies contradicted ones too
        return applied.index, len(x), int((x["outcome"] == "contradicted").sum())

    def gap(name):
        x = log[log["scenario"].isin(name)]
        return int(x["skus"].sum()), int(x.loc[x["outcome"] != "kept", "skus"].sum())
    none = (None, None)
    rows = [
        (1, "Strong seller, ample stock", "A", "", OBSERVED, *none, ids(strong & (cover >= AMPLE_DAYS))),
        (2, "Strong seller, constrained stock", "A", "", OBSERVED, *none, ids(strong & (cover <= THIN_DAYS))),
        (3, "Regional distribution", "C", "deferred", SIMULATED, *moved("regional_rollout")[1:], moved("regional_rollout")[0]),
        (4, "Contracting store distribution", "B", "demonstration", SIMULATED, *moved("contracting")[1:], moved("contracting")[0]),
        (5, "Partial style availability", "B", "demonstration", SIMULATED, *gap(["partial_style"]), partial["sku_id"]),
        (6, "Newly introduced", "A", "", OBSERVED, *none, ids(product["launch_date"].between(src.as_of - pd.Timedelta(days=90), src.as_of))),
        (7, "Clearance sales at some point in the window", "A", "", OBSERVED, *none, inv.loc[inv["clearance_sales_units"] > 0, "sku_id"]),
        (8, "Awaiting photography", "B", "demonstration", SIMULATED, *none, ids(stage == "Photography")),
        (9, "Ready to publish", "B", "demonstration", SIMULATED, *none, ids(stage == "Ready to publish")),
        (10, "Restored online", "B", "demonstration", SIMULATED, *gap(["temporary", "recurring", "partial_style"]), gaps.loc[gaps["end"].notna(), "sku_id"]),
        (11, "Recurring gap", "B", "demonstration", SIMULATED, *gap(["recurring"]), gaps.loc[gaps["episode"] > 1, "sku_id"]),
        (12, "Intentional exclusion", "B", "demonstration", SIMULATED, *none, ids(stage == "Intentionally excluded")),
    ]
    out = []
    for number, name, support, label, origin, proposed, refused, found in rows:
        n = len(set(found))
        label = label or "credible"
        if label == "demonstration" and proposed and refused == proposed:
            label = "contradicted"
        out.append((number, name, support, label, origin, proposed, refused, n, n if label == "credible" else 0, int(min(found)) if n else None))
    return pd.DataFrame(out, columns=list(COLUMNS)).astype({c: "Int64" for c in ("proposed", "contradicted", "example_sku")})
