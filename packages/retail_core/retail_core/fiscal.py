"""Fiscal period resolution against dim_calendar.

A Period is an inclusive date range plus its last-year counterpart. LY uses
dim_calendar.date_ly (same weekday, 364 days back), so weekday mix matches.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from . import db


@dataclass(frozen=True)
class Period:
    label: str
    start: date
    end: date
    ly_start: date
    ly_end: date

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def as_dict(self) -> dict:
        return {"label": self.label, "start": self.start.isoformat(), "end": self.end.isoformat(),
                "ly_start": self.ly_start.isoformat(), "ly_end": self.ly_end.isoformat(), "days": self.days}


def _d(x) -> date:
    """Normalize pandas/numpy/datetime values to a plain date."""
    if hasattr(x, "to_pydatetime"):
        x = x.to_pydatetime()
    return x.date() if hasattr(x, "date") and callable(x.date) else x


def _ly(d: date) -> date:
    return d - timedelta(days=364)


def _row(d: date) -> dict:
    df = db.query("select * from dim_calendar where date = ?", [d])
    if df.empty:
        raise ValueError(f"{d} is outside the fiscal calendar")
    return df.iloc[0].to_dict()


def make(label: str, start, end) -> Period:
    start, end = _d(start), _d(end)
    return Period(label, start, end, _ly(start), _ly(end))


def resolve(kind: str, as_of: date | None = None, n: int | None = None) -> Period:
    """kind: yesterday | last_week | wtd | last_n_weeks | mtd | last_month | qtd | ytd | last_n_days.
    'yesterday' is the as-of date itself: the latest day with complete data."""
    a = _d(as_of or db.as_of_date())
    r = _row(a)
    week_start = _d(r["week_start"])
    if kind == "yesterday":
        return make(f"{a:%a %b} {a.day}, {a.year}", a, a)
    if kind == "wtd":
        return make(f"Week-to-date (FY{r['fiscal_year']} wk {r['fiscal_week']})", week_start, a)
    if kind == "last_week":
        end = week_start - timedelta(days=1)
        rr = _row(end)
        return make(f"Last fiscal week (FY{rr['fiscal_year']} wk {rr['fiscal_week']})", end - timedelta(days=6), end)
    if kind == "last_n_weeks":
        n = n or 4
        # Completed fiscal weeks; if the as-of date is a week end, include the current week.
        end = a if a == week_start + timedelta(days=6) else week_start - timedelta(days=1)
        return make(f"Last {n} fiscal weeks", end - timedelta(days=7 * n - 1), end)
    if kind == "last_n_days":
        n = n or 7
        return make(f"Last {n} days", a - timedelta(days=n - 1), a)
    cal = db.query("select min(date) s, max(date) e from dim_calendar where fiscal_year = ? and fiscal_month = ?",
                   [r["fiscal_year"], r["fiscal_month"]]).iloc[0]
    if kind == "mtd":
        return make(f"{r['fiscal_month_name']} MTD (FY{r['fiscal_year']})", cal.s, a)
    if kind == "last_month":
        prev_end = _d(cal.s) - timedelta(days=1)
        rr = _row(prev_end)
        s = db.scalar("select min(date) from dim_calendar where fiscal_year = ? and fiscal_month = ?",
                      [rr["fiscal_year"], rr["fiscal_month"]])
        return make(f"{rr['fiscal_month_name']} (FY{rr['fiscal_year']})", s, prev_end)
    if kind == "qtd":
        s = db.scalar("select min(date) from dim_calendar where fiscal_year = ? and fiscal_quarter = ?",
                      [r["fiscal_year"], r["fiscal_quarter"]])
        return make(f"Q{r['fiscal_quarter']} QTD (FY{r['fiscal_year']})", s, a)
    if kind == "ytd":
        s = db.scalar("select min(date) from dim_calendar where fiscal_year = ?", [r["fiscal_year"]])
        return make(f"FY{r['fiscal_year']} YTD", s, a)
    raise ValueError(f"unknown period kind: {kind}")


def fiscal_week(fy: int, week: int) -> Period:
    df = db.query("select min(date) s, max(date) e from dim_calendar where fiscal_year=? and fiscal_week=?", [fy, week])
    s, e = df.iloc[0]
    return make(f"FY{fy} week {week}", s, e)
