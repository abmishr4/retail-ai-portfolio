"""Resolve business date phrases to fiscal periods.

The business clock is the dataset's as-of date (the latest complete day), never
the system clock. Every period carries its last-year counterpart (same weekday,
364 days back), so comparisons always match weekday for weekday.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from datetime import date, timedelta

from retail_core import db, fiscal
from retail_core.fiscal import Period

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "twelve": 12, "couple": 2, "few": 3}
DATE_VOCAB = ["yesterday", "today", "week", "weeks", "month", "months", "quarter", "year", "day", "days", "last",
              "this", "past", "since", "date", "friday", "monday", "thanksgiving", "christmas", "january", "february",
              "march", "april", "june", "july", "august", "september", "october", "november", "december", "weekend"]
NOT_TYPOS = {"weekly", "monthly", "quarterly", "yearly", "years", "match", "matches", "thirst"}
MONTHS = ["february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
          "december", "january"]
EVENT_ALIASES = {"black friday": "Black Friday", "cyber monday": "Cyber Monday", "thanksgiving": "Thanksgiving Day",
                 "memorial day": "Memorial Day Weekend", "labor day": "Labor Day Weekend",
                 "july 4": "Independence Day", "4th of july": "Independence Day", "fourth of july": "Independence Day",
                 "independence day": "Independence Day", "christmas": "Christmas Day", "easter": "Easter Sunday",
                 "back to school": "Back-to-School Peak", "back-to-school": "Back-to-School Peak"}


@dataclass
class DateMatch:
    period: Period
    phrase: str | None      # None = default used
    note: str = ""


SHORT = {m[:3]: m for m in MONTHS} | {"sept": "september"}
_SHORT = re.compile(rf"\b({'|'.join(sorted(SHORT, key=len, reverse=True))})\b\.?(?=\s*\d)|(?<=\d )({'|'.join(sorted(SHORT, key=len, reverse=True))})\b\.?")
_M = "|".join(MONTHS)
# One calendar day: "october 15, 2026", "15th of october", "2026-10-15" or "10/15/2026". Not "october 5%" or "october 3 weeks".
DAY = re.compile(rf"\b(?P<m1>{_M})\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\b(?![.,]?\d|\s*(?:%|percent|weeks?|days?|months?))(?:,?\s+(?P<y1>20\d\d)\b)?"
                 rf"|\b(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m2>{_M})\b(?:,?\s+(?P<y2>20\d\d)\b)?"
                 r"|\b(?P<y3>20\d\d)-(?P<n3>\d\d)-(?P<d3>\d\d)\b|\b(?P<n4>\d{1,2})/(?P<d4>\d{1,2})/(?P<y4>20\d\d)\b")
TO = r"\s*(?:to|through|thru|until|till|and|-|–)\s*(?:the\s+)?"


def _days(t: str, a: date) -> tuple[date, date, str] | None:
    """A calendar day, or a range of them, with the words that said so. None when no day is named; ValueError when it is no real date."""
    found = list(DAY.finditer(t))
    if not found:
        return None

    def read(m, year=None):
        g = m.groupdict()
        k = next(k for k in "1234" if g.get(f"d{k}"))
        month = int(g[f"n{k}"]) if k in "34" else (MONTHS.index(g[f"m{k}"]) + 1) % 12 + 1
        own = g[f"y{k}"]
        return month, int(g[f"d{k}"]), int(own) if own else year

    first = found[0]
    month, day, year = read(first)
    rest = t[first.end():]
    short = re.match(rf"{TO}(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*(?:%|percent|weeks?|days?|months?|{_M})|[/\d-])(?:,?\s+(20\d\d)\b)?", rest)   # "october 1 to 15"
    if len(found) > 1 and re.fullmatch(TO, t[first.end():found[1].start()]):
        month2, day2, year2 = read(found[1])
        words = t[first.start():found[1].end()]
    elif short and first["d1"]:
        month2, day2, year2 = month, int(short[1]), int(short[2]) if short[2] else None
        words = t[first.start():first.end() + short.end()]
    else:
        month2, day2, year2, words = month, day, year, first.group(0)
    said = year or year2
    end = date(year2 or year or a.year, month2, day2)
    if not said and end > a:   # no year given: the most recent one
        end = date(a.year - 1, month2, day2)
    start = date(year or end.year, month, day)
    if start > end and not year:   # "december 20 to january 5"
        start = date(end.year - 1, month, day)
    return start, end, words


def fix_typos(text: str) -> str:
    """Correct near-miss date words ('yestrday', 'lsat weeek') without touching other words."""
    out = []
    text = _SHORT.sub(lambda m: SHORT[m.group(1) or m.group(2)], text.lower())   # "oct 15" and "15 oct"
    for w in re.findall(r"[a-z0-9']+|[^a-z0-9']+", text):
        if w.isalpha() and len(w) >= 4 and w not in DATE_VOCAB and w not in NOT_TYPOS:
            m = difflib.get_close_matches(w, DATE_VOCAB, n=1, cutoff=0.8)
            out.append(m[0] if m and abs(len(m[0]) - len(w)) <= 2 else w)
        else:
            out.append(w)
    return "".join(out)


def default_period() -> Period:
    """The latest complete fiscal week."""
    a = db.as_of_date()
    wtd = fiscal.resolve("wtd", a)
    if wtd.days < 7:
        return fiscal.resolve("last_week", a)
    r = fiscal._row(a)
    return fiscal.make(f"Week {r['fiscal_week']}, FY{r['fiscal_year']}", wtd.start, wtd.end)


def _event(name: str, a: date, year: int | None = None) -> tuple[date, date] | None:
    from .data import events_in
    evs = [e for e in events_in(date(year, 1, 1) if year else a - timedelta(days=400), date(year, 12, 31) if year else a)
           if e["name"] == name and e["start"] <= str(a)]
    if not evs:
        return None
    e = max(evs, key=lambda x: x["start"])
    return date.fromisoformat(e["start"]), min(date.fromisoformat(e["end"]), a)


def resolve(text: str) -> DateMatch:
    """Resolve a phrase, then keep the period inside the data that exists."""
    d = _resolve(text)
    a = db.as_of_date()
    if d.phrase and d.period.end < a and re.search(rf"\bsince\s+(?:the\s+)?(?:(?:start|beginning)\s+of\s+)?{re.escape(d.phrase)}\b", fix_typos(text)) and (
            d.phrase in MONTHS or re.search(r"\bq[1-4]\b", d.phrase)):  # "since October" runs to today; "in October" does not
        d = DateMatch(fiscal.make(f"Since {d.period.start:%b} {d.period.start.day}, {d.period.start.year}", d.period.start, a), f"since {d.phrase}", d.note)
    first = fiscal._d(db.scalar("select min(order_date) from fact_orders"))
    if d.period.start < first <= d.period.end:
        p = fiscal.make(f"Since {first:%B} {first.day}, {first.year}", first, d.period.end)
        return DateMatch(p, d.phrase, f"History starts on {first:%B} {first.day}, {first.year}, so the period begins there.")
    return d


def _covered(fy: int, part: str, n: int, a: date) -> bool:
    """Whether a fiscal month or quarter has started by the as-of date and falls inside the history."""
    start, end = db.query(f"select min(date) s, max(date) e from dim_calendar where fiscal_year = ? and {part} = ?", [fy, n]).iloc[0]
    first = fiscal._d(db.scalar("select min(order_date) from fact_orders"))
    return start == start and start is not None and fiscal._d(start) <= a and fiscal._d(end) >= first


def _resolve(text: str) -> DateMatch:
    t = fix_typos(text)
    a = db.as_of_date()
    R = fiscal.resolve

    def m(kind, phrase, n=None, note=""):
        return DateMatch(R(kind, a, n), phrase, note)

    def outside(phrase):
        return DateMatch(default_period(), None, f"There is no data for {phrase}, so I used the latest complete fiscal week.")

    # A fiscal year written anywhere ("Q2 FY2025", "FY25 October") belongs to the quarter or month beside it.
    fiscal_year = re.search(r"\b(?:fy|fiscal(?: year)?)\s*'?(20)?(\d{2})\b", t)

    # "last/past N weeks|days|months"
    g = re.search(r"\b(?:last|past|previous|trailing)\s+(\d{1,3}|" + "|".join(NUM_WORDS) + r")\s+(week|day|month)s?\b", t)
    if g:
        n = int(g.group(1)) if g.group(1).isdigit() else NUM_WORDS[g.group(1)]
        unit = g.group(2)
        if unit == "week":
            return m("last_n_weeks", g.group(0), n)
        if unit == "day":
            return m("last_n_days", g.group(0), n)
        return DateMatch(fiscal.make(f"Last {n} months", a - timedelta(days=round(30.4 * n) - 1), a), g.group(0))

    # "since <event>" / "<event>"
    for alias, name in EVENT_ALIASES.items():
        if alias in t:
            near = re.escape(alias)
            year = re.search(rf"\b{near}(?:\s+(?:weekend|week|day|sales?))?,?\s+(?:in\s+|of\s+)?(20\d\d)\b|\b(20\d\d)\s+{near}", t)
            span = _event(name, a, int(year.group(1) or year.group(2)) if year else None)
            if year and not span:
                return outside(year.group(0))
            if span:
                s, e = span
                if re.search(r"\bsince\b[^.?]*" + re.escape(alias), t):
                    return DateMatch(fiscal.make(f"Since {name} ({s:%b} {s.day})", s, a), f"since {alias}")
                return DateMatch(fiscal.make(f"{name} {s.year}", s, e), alias)

    if re.search(r"\byesterday\b|\blatest day\b", t):
        return m("yesterday", "yesterday")
    if re.search(r"\btoday\b", t):
        return m("yesterday", "today", note="Data is complete through the as-of date, so 'today' is the latest complete day.")
    if re.search(r"\b(week[- ]to[- ]date|wtd|this week)\b", t):
        return m("wtd", "week to date")
    if re.search(r"\blast week\b", t):
        d = default_period()
        return DateMatch(d, "last week") if d.end == a else m("last_week", "last week")
    if re.search(r"\b(month[- ]to[- ]date|mtd|this month)\b", t):
        return m("mtd", "month to date")
    if re.search(r"\blast month\b", t):
        return m("last_month", "last month")
    if re.search(r"\b(quarter[- ]to[- ]date|qtd|this quarter)\b", t):
        return m("qtd", "quarter to date")
    if re.search(r"\b(year[- ]to[- ]date|ytd|this year|so far this year)\b", t):
        return m("ytd", "year to date")
    if re.search(r"\blast quarter\b", t):
        cur = R("qtd", a)
        prev_end = cur.start - timedelta(days=1)
        r = R("qtd", prev_end)
        return DateMatch(fiscal.make(r.label.replace(" QTD", ""), r.start, prev_end), "last quarter")
    if re.search(r"\blast year\b|\bprior year\b|\bfull year\b", t) and not re.search(r"\b(vs|versus|compared|than|from|against)\b.*\blast year\b", t):
        cur = R("ytd", a)
        end = cur.start - timedelta(days=1)
        return DateMatch(fiscal.make(f"FY{fiscal._row(end)['fiscal_year']}", R("ytd", end).start, end), "last year")

    g = re.search(r"\b(?:(20\d\d)\s+)?q([1-4])\b(?:,?\s+(?:of\s+)?(20\d\d)\b)?", t)
    if g:
        qn, year = int(g.group(2)), g.group(1) or g.group(3)
        cur = fiscal._row(a)
        fy = int(year) if year else 2000 + int(fiscal_year.group(2)) if fiscal_year else cur["fiscal_year"] if qn <= cur["fiscal_quarter"] else cur["fiscal_year"] - 1
        if not _covered(fy, "fiscal_quarter", qn, a):
            return outside(g.group(0))
        row = db.query("select min(date) s, max(date) e from dim_calendar where fiscal_year=? and fiscal_quarter=?", [fy, qn]).iloc[0]
        return DateMatch(fiscal.make(f"Q{qn} FY{fy}", row.s, min(fiscal._d(row.e), a)), g.group(0))

    g = re.search(rf"\bsince\s+(?:the\s+)?(?:(early|mid|middle of|late)[- ]+)?({'|'.join(MONTHS)})(?:\s+(\d{{1,2}})(?:st|nd|rd|th)?\b)?(?:,?\s+(20\d\d)\b)?", t)
    if g and (g.group(1) or g.group(3)):  # a point inside a calendar month; a whole month is handled below
        month, day = (MONTHS.index(g.group(2)) + 1) % 12 + 1, int(g.group(3) or {"early": 1, "late": 21}.get(g.group(1), 15))
        try:
            start = date(int(g.group(4) or a.year), month, day)
            if start > a and not g.group(4):
                start = start.replace(year=a.year - 1)
        except ValueError:
            return outside(g.group(0))
        if start > a:
            return outside(g.group(0))
        return DateMatch(fiscal.make(f"Since {start:%b} {start.day}, {start.year}", start, a), g.group(0))

    try:
        named = _days(t, a)
    except ValueError:
        return outside("that date")
    if named:
        s, e, words = named
        since = re.search(rf"\bsince\s+(?:the\s+)?{re.escape(words)}", t)
        first = fiscal._d(db.scalar("select min(order_date) from fact_orders"))
        if s > e or e > a or e < first:
            return outside(words)
        if since:
            return DateMatch(fiscal.make(f"Since {s:%b} {s.day}, {s.year}", s, a), f"since {words}")
        label = f"{s:%a %b} {s.day}, {s.year}" if s == e else f"{s:%b} {s.day}{'' if s.year == e.year else f', {s.year}'} to {e:%b} {e.day}, {e.year}"
        others = [m.group(0) for m in DAY.finditer(t) if m.group(0) not in words]
        return DateMatch(fiscal.make(label, s, e), words, f"I looked at {words.title()} only, not {others[0].title()}." if others else "")

    for i, name in enumerate(MONTHS, start=1):
        if re.search(rf"\b{name}\b", t) and not (name == "may" and not re.search(r"\b(in|for|during|of|this|last)\s+may\b", t)):
            cur = fiscal._row(a)
            fy = cur["fiscal_year"] if i <= cur["fiscal_month"] else cur["fiscal_year"] - 1
            year = re.search(rf"\b{name},?\s+(?:of\s+)?(20\d\d)\b", t)
            if year:  # fiscal January closes the year before
                fy = int(year.group(1)) - (name == "january")
                if not _covered(fy, "fiscal_month", i, a):
                    return outside(year.group(0))
            elif fiscal_year:
                fy = 2000 + int(fiscal_year.group(2))
                if not _covered(fy, "fiscal_month", i, a):
                    return outside(f"{name} {fiscal_year.group(0)}")
            row = db.query("select min(date) s, max(date) e from dim_calendar where fiscal_year=? and fiscal_month=?", [fy, i]).iloc[0]
            return DateMatch(fiscal.make(f"Fiscal {name.title()} FY{fy}", row.s, min(fiscal._d(row.e), a)), name)

    if fiscal_year:
        fy = 2000 + int(fiscal_year.group(2))
        row = db.query("select min(date) s, max(date) e from dim_calendar where fiscal_year = ?", [fy]).iloc[0]
        if row.s != row.s or row.s is None or fiscal._d(row.s) > a:
            return outside(fiscal_year.group(0))
        s, e = fiscal._d(row.s), min(fiscal._d(row.e), a)
        return DateMatch(fiscal.make(f"FY{fy}" + ("" if e == fiscal._d(row.e) else " YTD"), s, e), fiscal_year.group(0))

    return DateMatch(default_period(), None, "No period given, so I used the latest complete fiscal week.")
