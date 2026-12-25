"""Seasonality curves, retail holidays, weather events and the promotion calendar."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .calendar import fiscal_year_of


def _bump(doy: np.ndarray, peak: float, width: float) -> np.ndarray:
    d = np.minimum(np.abs(doy - peak), 365 - np.abs(doy - peak))
    return np.exp(-0.5 * (d / width) ** 2)


def season_curve(profile: str, doy: np.ndarray) -> np.ndarray:
    """Relative demand by day of year for each class season profile."""
    if profile == "summer":
        return 0.35 + 1.6 * _bump(doy, 170, 45)
    if profile == "winter":
        return 0.35 + 1.5 * _bump(doy, 345, 40) + 0.6 * _bump(doy, 20, 25)
    if profile == "spring":
        return 0.35 + 1.7 * _bump(doy, 115, 32)
    if profile == "bts":
        return 0.75 + 1.3 * _bump(doy, 222, 16)
    if profile == "holiday":
        return 0.8 + 1.6 * _bump(doy, 350, 20)
    return np.ones_like(doy, dtype=float)


# Weeks after the selling season when leftover seasonal stock is cleared.
POST_SEASON = {"summer": (227, 273), "winter": (15, 59), "spring": (152, 196),
               "holiday": (360, 385), "bts": (258, 288)}


def thanksgiving(year: int) -> date:
    d = date(year, 11, 1)
    first_thu = d + timedelta(days=(3 - d.weekday()) % 7)
    return first_thu + timedelta(days=21)


def memorial_day(year: int) -> date:
    d = date(year, 5, 31)
    return d - timedelta(days=d.weekday())


def labor_day(year: int) -> date:
    d = date(year, 9, 1)
    return d + timedelta(days=(0 - d.weekday()) % 7)


def easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def build_external_events(rng: np.random.Generator, start: date, end: date) -> list[dict]:
    """Dated events with store/online multipliers. Region None means national."""
    ev: list[dict] = []

    def add(name, d0, days, store, online, kind, regions=None, classes=None, class_mult=1.0, note=""):
        ev.append({"name": name, "start": d0.isoformat(), "end": (d0 + timedelta(days=days - 1)).isoformat(),
                   "store_mult": store, "online_mult": online, "type": kind, "regions": regions,
                   "classes": classes, "class_mult": class_mult, "description": note})

    for y in range(start.year, end.year + 1):
        tg = thanksgiving(y)
        add("Thanksgiving Day", tg, 1, 0.35, 1.5, "holiday", note="Most stores on reduced hours.")
        add("Black Friday", tg + timedelta(days=1), 1, 2.7, 2.1, "holiday", note="Biggest store traffic day.")
        add("Holiday Weekend", tg + timedelta(days=2), 2, 1.6, 1.5, "holiday")
        add("Cyber Monday", tg + timedelta(days=4), 1, 1.0, 2.9, "holiday", note="Biggest online day.")
        xmas = date(y, 12, 25)
        sat = xmas - timedelta(days=(xmas.weekday() - 5) % 7 or 7)
        add("Super Saturday", sat, 1, 1.7, 1.2, "holiday")
        add("Christmas Eve", date(y, 12, 24), 1, 1.3, 0.7, "holiday")
        add("Christmas Day", xmas, 1, 0.02, 0.5, "holiday", note="Stores closed.")
        add("After-Christmas Returns & Gift Cards", date(y, 12, 26), 3, 1.35, 1.2, "holiday")
        add("Easter Sunday", easter(y), 1, 0.45, 0.9, "holiday")
        add("Memorial Day Weekend", memorial_day(y) - timedelta(days=2), 3, 1.25, 1.15, "holiday")
        add("Independence Day", date(y, 7, 4), 1, 0.75, 0.9, "holiday")
        add("Labor Day Weekend", labor_day(y) - timedelta(days=2), 3, 1.2, 1.15, "holiday")
        add("Back-to-School Peak", date(y, 7, 28), 21, 1.12, 1.1, "seasonal",
            classes=["Kids Tops", "Kids Bottoms", "Kids Sneakers", "Storage"], class_mult=1.35)
        # Weather: one winter storm and one heat wave per year in a random region.
        r = ["Northeast", "Midwest"][int(rng.integers(2))]
        d0 = date(y, 1, 10) + timedelta(days=int(rng.integers(0, 40)))
        add(f"Winter Storm ({r})", d0, 3, 0.45, 1.15, "weather", regions=[r],
            classes=["Snow Tools", "Jackets", "Mens Boots", "Womens Boots"], class_mult=1.8)
        r = ["South", "West"][int(rng.integers(2))]
        d0 = date(y, 7, 5) + timedelta(days=int(rng.integers(0, 30)))
        add(f"Heat Wave ({r})", d0, 5, 0.9, 1.05, "weather", regions=[r],
            classes=["Coolers", "Womens Sandals", "Mens Sandals"], class_mult=1.6)
    # Planted: an early cold snap in the most recent November (see ground truth).
    add("Early Cold Snap (Midwest & Northeast)", date(end.year, 11, 2), 14, 1.05, 1.05, "weather",
        regions=["Midwest", "Northeast"],
        classes=["Jackets", "Fleece", "Kids Outerwear", "Womens Boots", "Mens Boots"], class_mult=1.6,
        note="Unseasonably cold two weeks; outerwear and boots demand jumped.")
    return [e for e in ev if date.fromisoformat(e["end"]) >= start and date.fromisoformat(e["start"]) <= end]


def build_promotions(rng: np.random.Generator, classes: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Class-level price promotions. Lift follows a planted elasticity: lift = 1 + 2.2 x discount."""
    rows, pid = [], 1
    d = start
    names = classes["class_name"].tolist()
    while d <= end:
        for _ in range(10):
            cls = names[int(rng.integers(len(names)))]
            s = d + timedelta(days=int(rng.integers(0, 24)))
            dur = int(rng.integers(7, 15))
            disc = float(rng.choice([0.15, 0.2, 0.25, 0.3]))
            rows.append({"promo_id": pid, "promo_name": f"{cls} Event", "scope": "CLASS", "scope_value": cls,
                         "start_date": s, "end_date": s + timedelta(days=dur - 1), "discount_pct": disc,
                         "planted_lift": round(1 + 2.2 * disc, 3)})
            pid += 1
        d += timedelta(days=28)
    for y in range(start.year, end.year + 1):
        tg = thanksgiving(y)
        for name, s, days, scope, val, disc in [
            ("Black Friday Sale", tg + timedelta(days=1), 4, "ALL", "ALL", 0.25),
            ("Memorial Day Outdoor Sale", memorial_day(y) - timedelta(days=4), 5, "DIVISION", "Outdoor & Garden", 0.2),
            ("Fourth of July Sale", date(y, 7, 1), 5, "DIVISION", "Outdoor & Garden", 0.2),
            ("Labor Day Sale", labor_day(y) - timedelta(days=3), 4, "ALL", "ALL", 0.15),
        ]:
            rows.append({"promo_id": pid, "promo_name": name, "scope": scope, "scope_value": val,
                         "start_date": s, "end_date": s + timedelta(days=days - 1), "discount_pct": disc,
                         "planted_lift": 1.0})  # sitewide lift comes from the day-level event multiplier
            pid += 1
    p = pd.DataFrame(rows)
    p = p[(p["end_date"] >= start) & (p["start_date"] <= end)].reset_index(drop=True)
    for c in ("start_date", "end_date"):
        p[c] = pd.to_datetime(p[c])
    p["fiscal_year"] = [fiscal_year_of(x.date()) for x in p["start_date"]]
    return p
