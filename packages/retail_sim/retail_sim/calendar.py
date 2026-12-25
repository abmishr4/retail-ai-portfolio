"""4-5-4 retail fiscal calendar (NRF style).

A fiscal year ends on the Saturday closest to January 31 of the following
calendar year and is labeled by the calendar year in which it starts, so
fiscal 2025 runs from early February 2025 to late January 2026. Some years
have 53 weeks; the extra week belongs to the last month.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

MONTH_WEEKS = [4, 5, 4, 4, 5, 4, 4, 5, 4, 4, 5, 4]
MONTH_NAMES = ["February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December", "January"]


def fiscal_year_end(fy: int) -> date:
    """Saturday closest to Jan 31 of fy + 1."""
    anchor = date(fy + 1, 1, 31)
    candidates = [anchor + timedelta(days=k) for k in range(-3, 4)]
    return next(d for d in candidates if d.weekday() == 5)


def fiscal_year_start(fy: int) -> date:
    return fiscal_year_end(fy - 1) + timedelta(days=1)


def fiscal_year_of(d: date) -> int:
    fy = d.year
    if d < fiscal_year_start(fy):
        fy -= 1
    elif d > fiscal_year_end(fy):
        fy += 1
    return fy


def _week_to_month(week: int) -> int:
    total = 0
    for m, n in enumerate(MONTH_WEEKS, start=1):
        total += n
        if week <= total:
            return m
    return 12  # week 53


def build_calendar(first_fy: int, last_fy: int) -> pd.DataFrame:
    rows = []
    for fy in range(first_fy - 1, last_fy + 1):
        start, end = fiscal_year_start(fy), fiscal_year_end(fy)
        n_weeks = ((end - start).days + 1) // 7
        d = start
        while d <= end:
            offset = (d - start).days
            week = offset // 7 + 1
            dow = offset % 7 + 1  # 1 = Sunday
            month = _week_to_month(week)
            if fy >= first_fy:
                rows.append({
                    "date": d,
                    "fiscal_year": fy,
                    "fiscal_quarter": (month - 1) // 3 + 1,
                    "fiscal_month": month,
                    "fiscal_month_name": MONTH_NAMES[month - 1],
                    "fiscal_week": week,
                    "fiscal_day_of_week": dow,
                    "weeks_in_year": n_weeks,
                    "week_start": start + timedelta(days=(week - 1) * 7),
                    "week_end": start + timedelta(days=(week - 1) * 7 + 6),
                    "fiscal_week_id": fy * 100 + week,
                    "fiscal_month_id": fy * 100 + month,
                })
            d += timedelta(days=1)

    cal = pd.DataFrame(rows)
    # Last-year date: same weekday 364 days back (restated calendar, the usual retail convention,
    # so a 53-week year does not push every comparison off by a week).
    cal["date_ly"] = [d - timedelta(days=364) for d in cal["date"]]
    cal["calendar_year"] = [d.year for d in cal["date"]]
    cal["calendar_month"] = [d.month for d in cal["date"]]
    cal["day_of_year"] = [d.timetuple().tm_yday for d in cal["date"]]
    cal["weekday_name"] = [d.strftime("%A") for d in cal["date"]]
    for c in ("date", "date_ly", "week_start", "week_end"):
        cal[c] = pd.to_datetime(cal[c])
    return cal
