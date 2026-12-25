"""Executive number formatting, one owner for every product.

Rules: magnitude scaling ($1.23M, $45.6K), clean whole thousands ($30K),
exact counts under 10,000, explicit signs on changes (+4.2%, -142 bps),
and no misleading precision.
"""
from __future__ import annotations

import math


def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def money(x, decimals: int = 2) -> str:
    if _bad(x):
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(float(x))
    if a >= 995_000_000:
        return f"{sign}${a / 1e9:.{decimals}f}B"
    if a >= 995_000:
        return f"{sign}${a / 1e6:.{decimals}f}M"
    if a >= 10_000:
        v = a / 1e3
        return f"{sign}${v:.0f}K" if abs(v - round(v)) < 0.05 else f"{sign}${v:.1f}K"
    if a >= 1_000:
        return f"{sign}${a:,.0f}"
    return f"{sign}${a:,.2f}"


def count(x) -> str:
    if _bad(x):
        return "n/a"
    a = abs(float(x))
    sign = "-" if x < 0 else ""
    if a < 10_000:
        return f"{sign}{a:,.0f}"
    if a < 995_000:
        v = a / 1e3
        return f"{sign}{v:.0f}K" if abs(v - round(v)) < 0.05 else f"{sign}{v:.1f}K"
    return f"{sign}{a / 1e6:.2f}M"


def pct(x, decimals: int = 1, signed: bool = False) -> str:
    """x is a fraction (0.042 -> 4.2%)."""
    if _bad(x):
        return "n/a"
    s = f"{x * 100:+.{decimals}f}%" if signed else f"{x * 100:.{decimals}f}%"
    return s.replace("+0.0%", "0.0%").replace("-0.0%", "0.0%")


def change(x, decimals: int = 1) -> str:
    return pct(x, decimals, signed=True)


def bps(x) -> str:
    """x is a fraction difference (0.0142 -> +142 bps)."""
    if _bad(x):
        return "n/a"
    return f"{x * 10_000:+.0f} bps"


def ratio(num, den):
    """Safe ratio of sums: None when the denominator is zero."""
    try:
        return None if not den else float(num) / float(den)
    except (TypeError, ValueError):
        return None


def yoy(ty, ly):
    return None if not ly else float(ty) / float(ly) - 1
