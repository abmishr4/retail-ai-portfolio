"""The browse taxonomy as a directed acyclic graph.

A category may sit under several parents, so "everything below this page" is a
*set* of leaves. Adding up children would count a shared leaf twice.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import pandas as pd

from retail_core import db


@dataclass
class Taxonomy:
    nodes: dict[int, dict]          # category_id -> {title, url_path, class_id, is_active}
    edges: list[tuple[int, int]]    # (parent, child)

    @classmethod
    def from_frames(cls, nodes: pd.DataFrame, edges: pd.DataFrame) -> Taxonomy:
        items = {int(r.category_id): {"title": r.title, "url_path": r.url_path, "is_active": bool(r.is_active),
                                      "class_id": None if pd.isna(r.class_id) else int(r.class_id)}
                 for r in nodes.itertuples()}
        return cls(items, sorted({(int(r.parent_id), int(r.child_id)) for r in edges.itertuples()}))

    @classmethod
    def load(cls) -> Taxonomy:
        return cls.from_frames(db.query("select * from dim_site_category"),
                               db.query("select * from dim_site_category_edge"))

    @cached_property
    def children(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for p, c in self.edges:
            out.setdefault(p, []).append(c)
        return out

    @cached_property
    def parents(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for p, c in self.edges:
            out.setdefault(c, []).append(p)
        return out

    @cached_property
    def roots(self) -> list[int]:
        return [n for n in self.nodes if n not in self.parents]

    def reachable(self, start: int) -> set[int]:
        seen, stack = set(), [start]
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(self.children.get(node, []))
        return seen

    def has_cycle(self) -> bool:
        """Kahn's algorithm: a graph is acyclic iff every node can be peeled off."""
        indegree = {n: len(self.parents.get(n, [])) for n in self.nodes}
        ready = [n for n, d in indegree.items() if d == 0]
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            for child in self.children.get(node, []):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        return visited != len(self.nodes)

    def leaves(self, node: int) -> set[int]:
        """Unique leaf categories at or below `node`."""
        return {n for n in self.reachable(node) if self.nodes[n]["class_id"] is not None}

    def membership(self) -> pd.DataFrame:
        """(category_id, class_id), one row per unique leaf class under each category."""
        rows = {(n, self.nodes[leaf]["class_id"]) for n in self.nodes for leaf in self.leaves(n)}
        return pd.DataFrame(sorted(rows), columns=["category_id", "class_id"])
