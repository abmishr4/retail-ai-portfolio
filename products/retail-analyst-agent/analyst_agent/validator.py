"""Checks that run before an answer is shown.

1. Reconciliation: parts add up to the whole.
2. Number tracing: any LLM-written sentence may only use numbers that already
   appear in the computed facts. One stray figure rejects the whole text.
"""
from __future__ import annotations

import re

NUMBER = re.compile(r"[-+−]?\$?\d[\d,]*(?:\.\d+)?\s?(?:%|bps|[KMB]\b)?")


def numbers(text: str) -> set[str]:
    """Normalized numeric tokens: sign and commas dropped, so '-$1,200' equals '$1200'."""
    out = set()
    for tok in NUMBER.findall(text):
        t = re.sub(r"[\s,+\-−]", "", tok).rstrip(".")
        out.add(t)
    return out


def untraced(text: str, facts: str) -> set[str]:
    """Numbers in `text` that do not appear in `facts`."""
    return numbers(text) - numbers(facts)


def reconcile(label: str, parts: list[float], whole: float | None, tol: float = 0.005) -> dict:
    total = sum(parts)
    ok = whole is not None and abs(total - whole) <= max(abs(whole) * tol, 0.51)
    return {"label": label, "ok": bool(ok)}
