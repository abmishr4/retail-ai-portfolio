"""Second pair of eyes on the top of each page: an LLM if a key is set, fixed rules otherwise.

Flags are advisory. Nothing here reorders tiles.
"""
from __future__ import annotations

import json
from datetime import date

from retail_core import llm
from retail_core.formatting import change, count, money

from .taxonomy import Taxonomy


def top_tiles(tax: Taxonomy, tiles: dict, top_n: int) -> dict[int, list[dict]]:
    """Leading tiles of the home page and of every page directly under it."""
    pages = [p for root in tax.roots for p in [root, *tax.children.get(root, [])]]
    return {p: tiles[p][:top_n] for p in pages if p in tiles}


def rule_checks(tax: Taxonomy, tiles: dict, seasons: dict[int, str], as_of: date, cfg: dict) -> list[dict]:
    flags = []
    for page, top in top_tiles(tax, tiles, cfg["top_n"]).items():
        first, signals = top[0], top[0]["signals"]
        profiles = [seasons[tax.nodes[leaf]["class_id"]] for leaf in tax.leaves(first["category_id"])]
        months = cfg["season_months"]
        out_of_season = profiles and all(p in months and as_of.month not in months[p] for p in profiles)
        issues = []
        if out_of_season:
            issues.append("Ranked first but its products are out of season")
        if signals["momentum"] <= cfg["declining_momentum"]:
            issues.append(f"Ranked first while sales are down {change(signals['momentum'])}")
        best_visits = max(t["signals"]["visits"] for t in tiles[page])
        if signals["visits"] < cfg["thin_traffic_ratio"] * best_visits:
            issues.append("Ranked first on far less page traffic than a sibling")
        flags += [{"page_id": page, "page": tax.nodes[page]["title"], "category_id": first["category_id"],
                   "category": first["title"], "issue": i} for i in issues]
    return flags


def audit(tax: Taxonomy, tiles: dict, seasons: dict[int, str], as_of: date, cfg: dict) -> dict:
    top = top_tiles(tax, tiles, cfg["top_n"])
    pages = [{"page_id": p, "page": tax.nodes[p]["title"], "tiles": [
        {"category_id": t["category_id"], "title": t["title"], "rank": t["rank"],
         "sales": money(t["signals"]["sales"]), "visits": count(t["signals"]["visits"]),
         "momentum": change(t["signals"]["momentum"])} for t in ts]} for p, ts in top.items()]
    prompt = (f"Today is {as_of:%B %d, %Y}. These are the top category tiles on each page of a general "
              "merchandise website. List only rankings a merchandiser would question (out of season, "
              'declining, odd for the page). Reply as JSON: [{"page_id": int, "category_id": int, '
              '"issue": "one sentence"}]. Reply [] if all look reasonable.\n' + json.dumps(pages))
    fallback = lambda: rule_checks(tax, tiles, seasons, as_of, cfg)  # noqa: E731
    result = llm.generate(prompt, fallback, as_json=True)
    if not result.used_llm:
        return {"method": "rules", "flags": result.value}
    # Trust the model only for flags that point at tiles it was actually shown.
    shown = {(p, t["category_id"]) for p, ts in top.items() for t in ts}
    flags = [{"page_id": f["page_id"], "page": tax.nodes[f["page_id"]]["title"], "category_id": f["category_id"],
              "category": tax.nodes[f["category_id"]]["title"], "issue": str(f.get("issue", ""))[:200]}
             for f in (result.value if isinstance(result.value, list) else [])
             if isinstance(f, dict) and (f.get("page_id"), f.get("category_id")) in shown]
    return {"method": "llm", "flags": flags}
