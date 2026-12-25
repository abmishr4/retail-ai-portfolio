"""Checks that run before an answer is shown.

1. Reconciliation: parts add up to the whole.
2. Number tracing: a model-written sentence may only use numbers found in the
   tool results. Rounding is fine; dates and spans such as "6 weeks" are not figures.
"""
from __future__ import annotations

import re

MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?"
         r"|nov(?:ember)?|dec(?:ember)?)\b\.?")
# A date must not swallow part of a figure: "may 5%" and "$12 may" stay figures.
START, END = r"(?<![\d$.,])\b", r"\b(?![-\d,.]*\d|\s?(?:%|percent|bps|[KMB]\b|thousand|million|billion))"
NOT_FIGURES = re.compile("|".join([
    r"\b\d{4}-\d{2}-\d{2}\b",
    rf"\b{MONTH}\s\d{{1,2}}(?:st|nd|rd|th)?(?:\s?(?:-|–|to)\s?\d{{1,2}})?(?:,?\s20\d\d)?{END}",
    rf"{START}\d{{1,2}}(?:st|nd|rd|th)?\s{MONTH}(?:,?\s20\d\d{END})?",
    rf"\b{MONTH}\s20\d\d{END}",
    rf"\b(?:in|since|from|during|to|than|vs|versus|against|fiscal(?: year)?)\s20\d\d{END}",
    rf"\bfy\s?(?:20)?\d\d{END}", rf"\bq[1-4]{END}", rf"\b(?:week|wk|top)\s\d{{1,2}}{END}",
    rf"{START}\d{{1,3}}[- ](?:(?:fiscal|full|straight|consecutive)\s)?(?:day|week|month|quarter|year)s?\b",
]), re.I)
NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b|bps\b|[KMB]\b|thousand\b|million\b|billion\b)?")
SCALE = {"K": 1e3, "THOUSAND": 1e3, "M": 1e6, "MILLION": 1e6, "B": 1e9, "BILLION": 1e9}


def _figures(text: str) -> list[tuple[str, str, float, float]]:
    """(token, unit, value, half of its last digit). Signs are dropped."""
    out = []
    for tok in NUMBER.findall(NOT_FIGURES.sub(" ", text)):
        t = re.sub(r"[\s,]", "", tok).replace("percent", "%")
        digits, tail = re.match(r"\$?([\d.]+)(.*)", t).groups()
        scale = SCALE.get(tail.upper(), 1)
        unit = "$" if t.startswith("$") else tail if tail in ("%", "bps") else ""
        decimals = len(digits.partition(".")[2])
        out.append((t, unit, float(digits) * scale, 0.5 * 10 ** -decimals * scale))
    return out


def untraced(text: str, facts: str) -> set[str]:
    """Numbers in `text` that are neither in `facts` nor a rounding of one that is."""
    known = _figures(facts)

    def ok(unit, value, half) -> bool:
        return any(unit == u and h <= half and abs(value - v) <= min(half, 0.1 * v) + 1e-9 for _, u, v, h in known)

    return {t for t, unit, value, half in _figures(text) if not ok(unit, value, half)}


def reconcile(label: str, parts: list[float], whole: float | None, tol: float = 0.005) -> dict:
    total = sum(parts)
    ok = whole is not None and abs(total - whole) <= max(abs(whole) * tol, 0.51)
    return {"label": label, "ok": bool(ok)}
