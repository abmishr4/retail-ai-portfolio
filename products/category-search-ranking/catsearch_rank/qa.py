"""Publish gates for the feed, plus warnings that deserve a look but do not block."""
from __future__ import annotations

from .taxonomy import Taxonomy


def run_checks(tax: Taxonomy, tiles: dict, destinations: list[dict]) -> dict[str, bool]:
    active = {i for i, n in tax.nodes.items() if n["is_active"]}
    acyclic = not tax.has_cycle()
    reachable = set().union(*[tax.reachable(r) for r in tax.roots]) if tax.roots else set()
    return {
        "single_root": len(tax.roots) == 1,
        "no_cycles": acyclic,
        "active_leaves_reachable": all(i in reachable for i in active if tax.nodes[i]["class_id"] is not None),
        "every_parent_has_tiles": all(p in tiles for p in tax.children if p in active),
        "no_duplicate_ranks": all(sorted(t["rank"] for t in ts) == list(range(1, len(ts) + 1))
                                  for ts in tiles.values()),
        "redirect_targets_active": all(d["destination"]["category_id"] in active
                                       for d in destinations if d["label"] == "redirect"),
    }


def warnings(tiles: dict) -> dict:
    all_tiles = [t for ts in tiles.values() for t in ts]
    return {
        "tied_scores": sum(len(ts) - len({t["score"] for t in ts}) for ts in tiles.values()),
        "stale_categories": sorted({t["title"] for t in all_tiles if t["signals"]["visits"] == 0}),
    }
