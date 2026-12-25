"""Checks that run before an answer is shown.

1. Reconciliation: parts add up to the whole.
2. Number tracing: a model-written sentence may only use numbers found in the
   tool results. Rounding is fine; dates and spans such as "6 weeks" are not figures.
   It must also describe the same metric: "sales rose 5%" fails when only orders rose 5%.
   A direction counts as part of the number: "down 12.4%" needs -12.4% in the
   results. A bare "12.4%" may match either sign.
"""
from __future__ import annotations

import re
from typing import NamedTuple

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
NUMBER = re.compile(r"\$?[-−]?\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b|bps\b|basis points?\b|[KMB]\b|thousand\b|million\b|billion\b)?")
SCALE = {"K": 1e3, "THOUSAND": 1e3, "M": 1e6, "MILLION": 1e6, "B": 1e9, "BILLION": 1e9}

# Direction words before a number: "down 5%", "a decline of 5%", "fell sharply in the West by 5%".
FALL = (r"down|fell|fall(?:s|ing|en)?|drop(?:s|ped|ping)?(?![- ]?ship)|declin(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|los(?:t|e|es|ing|s)|shed|cut"
        r"|softened|sagged|slid|slipped|dipped|sank|shrank|shrunk|plunged|tumbled|contracted|reduced|reduction|minus|negative")
RISE = (r"up|rose|ris(?:e|es|ing|en)|gr(?:ew|ow|ows|owing|own|owth)|gain(?:s|ed|ing)?|increas(?:e|es|ed|ing)|climb(?:s|ed|ing)?|jump(?:s|ed|ing)?"
        r"|surged?|soared|spiked|added|expanded|advanced|rebounded|positive")
BEFORE = re.compile(rf"\b(?<!make )(?<!makes )(?<!made )(?<!making )(?:(?P<fall>{FALL}|(?:lower|below)(?=\sby\b))|(?P<rise>{RISE}|(?:higher|above)(?=\sby\b)))\b", re.I)
HEDGE = r"(?:about|around|roughly|nearly|almost|approximately|just|only|over|under|more than|less than|some|an?|another|by|of|was|were|is|are|~)"
CLOSE = re.compile(rf"\s*(?:{HEDGE}\s*)*", re.I)                              # nothing but hedges in between
LEVEL = re.compile(r"\b(?:to|from|at|in|on|for|across|among|with|since|during|between)\s*(?:(?:about|around|nearly|just|only|an?|the)\s*)*$", re.I)
OTHER = re.compile(r"\b(?:and|but|while|with|as|which|when|to|from|at|despite|alongside|amid)\b", re.I)  # the number belongs to something else
# Direction words after a number: "5% lower", "a 5% sales decline".
SKIP = r"(?:year[- ](?:over|on)[- ]year\s+)?(?:(?!(?:of|the|from|to|and|or|in|on|at|was|were|is|are|with|while|but|as|for|than|by|a|an|alongside|amid|despite|against|after|before)\b)[a-z][a-z/-]*\s+){0,2}?"
NEXT = r"\b(?!\s+(?:by\s+)?[-+−]?\$?\d)"                                      # "$5K up 3%": the word goes with the 3%
AFTER = re.compile(rf"\s*{SKIP}(?:(?P<fall>lower|below|less|fewer|down|decline|decrease|drop(?![- ]?ship)|fall|loss|dip|reduction"
                   rf"|smaller|weaker|behind)|(?P<rise>higher|above|more|up|increase|rise|gain|growth|jump|larger|bigger|stronger|ahead)){NEXT}", re.I)
AFTER_COUNT = re.compile(rf"\s*(?:(?P<fall>lower|below|less|fewer)|(?P<rise>higher|above|more)){NEXT}", re.I)


# A sign touches the number and follows a break, so "5-6%" and "FY-26" are not negative.
SIGN = re.compile(r"(?:(?<![\w%)])[-+−–]\$?|\$[-−])$")
# A sign with a space after it: "changed by - 12.4%", "Growth: + 12.4%". A spaced hyphen elsewhere is a dash or a bullet.
SPACED = re.compile(r"(?:(?<![\d%)KMB])(?<![\d%)KMB] )[+−]|(?:\b(?:by|of|was|were|is|are|at|to|moved|changed)|[:=(]) ?[-–]) +\$?$", re.I)
# A label and its value: "Sales growth: 12.4%", "Decline vs last year = 5%", "| Sales growth | 12.4% |".
LABEL = re.compile(rf"\s*(?:\([^)\n]*\)|yoy|(?:vs\.?|versus|from|on) (?:last|the prior|the previous) year|year[- ](?:over|on)[- ]year"
                   rf"|rate|was|is|\s)*[:=|–—-]\s*\$?(?:{HEDGE}\s*)*", re.I)


# How a sentence names each metric. Longer names come first, so "revenue per visit" is not read as "revenue".
NAMES = re.compile("|".join(f"(?P<{k}>{v})" for k, v in {
    "short_pick_rate": r"short[- ]?picks?(?:[- ]rate)?", "rpv": r"(?:revenue|sales) per visit|\bRPV\b",
    "upt": r"units per (?:order|transaction)|items per order|\bUPT\b", "aov": r"average order(?: value)?|\bAOV\b|basket (?:size|value)",
    "aur": r"average (?:(?:unit|selling) )*(?:price|retail)|price per unit|\bunit (?:price|retail)|\bAUR\b", "gm_pct": r"(?:gross )?margin (?:rate|percent(?:age)?|%)|\bGM(?: rate| ?%)",
    "gm": r"gross margin|\bmargin dollars", "promo_share": r"promo(?:tion(?:al)?)? share", "clearance_share": r"clearance share",
    "conversion": r"\bconver(?:sion(?: rate)?|t(?:s|ed|ing)?)\b", "visits": r"\bvisits?\b|\btraffic\b", "orders": r"\borders?\b|\btransactions?\b",
    "promo": r"\bpromo(?:tion(?:al|s)?|s)?\b(?: (?:items?|products?|sales|revenue))?|\bmarkdowns?\b|\bdiscount\w*", "clearance": r"\bclearance\b(?: (?:items?|products?|sales|revenue))?",
    "margin": r"\bmargins?\b", "basket": r"\bbaskets?\b", "price": r"(?<!regular )(?<!regular-)(?<!full )(?<!full-)\bpric(?:es?|ing)\b(?![- ](?:tier|type|sales|items?|products?))",
    "units": r"\bunits?\b(?: sales)?", "sales": r"\bsales\b|\brevenue\b"}.items()), re.I)
# Everyday words that fit more than one metric: "promotional sales made up 14.6%" is a promo share, "$2M of promotional sales" is sales.
LOOSE = {"promo": {"promo_share", "clearance_share", "sales"}, "clearance": {"clearance_share", "sales"}, "margin": {"gm", "gm_pct"},
         "gm": {"gm", "gm_pct"}, "basket": {"aov", "upt"}, "price": {"aur"}}
RATES = {"short_pick_rate", "gm_pct", "promo_share", "clearance_share", "conversion"}  # the only ones that move in basis points
NOT_MONEY = {"short_pick_rate", "gm_pct", "promo_share", "clearance_share", "conversion", "orders", "visits", "units", "upt"}
TIE = re.compile(rf"\s+(?:{FALL}|{RISE}|was|were|is|are|came|reached|hit|stood|totall?ed|averaged)\b(?:\s+(?:{FALL}|{RISE}|to|at|by|in|sharply|slightly)\b)*"
                 rf"\s*(?:{HEDGE}\s*)*[-+−$(]*", re.I)


class Figure(NamedTuple):
    token: str
    unit: str
    value: float       # always positive
    half: float        # half of its last digit
    at: int            # where it starts, once dates are masked
    signs: frozenset   # every direction stated for it: empty, {1}, {-1}, or both when the text contradicts itself


def _side(m: re.Match | None) -> set[int]:
    return set() if m is None else {-1 if m["fall"] else 1}


def _before(gap: str, unit: str, signed: bool) -> set[int]:
    """The direction stated between the previous number and this one, if it belongs to this one."""
    words = list(BEFORE.finditer(gap))
    if not words:
        return set()
    between = gap[words[-1].end():]
    if re.fullmatch(r"\s*\(?\s*", between):
        return _side(words[-1]) if "(" not in between or unit in ("%", "bps") else set()
    if unit and LABEL.fullmatch(between):  # "Growth: -5%" is a fall, so a written sign outranks the label
        return set() if signed else _side(words[-1])
    close = CLOSE.fullmatch(re.sub(r"^\s*,(?=\s*by\b)", "", between)) is not None
    if not close:
        by = re.search(r"\bby\s*(?:(?:about|around|nearly|just|only|an?|over)\s*)*$", between, re.I)
        blocked = re.search(r"[.;:()\n\"{}|\[\]]", between) or re.search(r"\b(?:and|but|while)\b", between, re.I)
        if blocked or unit == "" and not by:  # "sales fell in all 12 classes"
            return set()
        if not by and "#" in between and unit == "$":  # "down over 6 weeks $36K"
            return set()
        if not by and ("," in between or LEVEL.search(between) or OTHER.search(between)):
            return set()
    return _side(words[-1])


def _figures(text: str) -> list[Figure]:
    out, text, prev = [], NOT_FIGURES.sub(" # ", text), 0  # "#" marks where a date or span was
    for m in NUMBER.finditer(text):
        raw, start = m.group(), m.start()
        first = start + re.search(r"\d", raw).start()
        t = re.sub(r"[\s,\-−]", "", raw).replace("percent", "%")
        t = re.sub(r"basispoints?", "bps", t, flags=re.I)
        digits, tail = re.match(r"\$?([\d.]+)(.*)", t).groups()
        scale = SCALE.get(tail.upper(), 1)
        unit = "$" if t.startswith("$") else tail if tail in ("%", "bps") else ""
        value, half = float(digits) * scale, 0.5 * 10 ** -len(digits.partition(".")[2]) * scale
        lead = text[max(0, first - 24):first]
        mark = SIGN.search(lead) or SPACED.search(lead)
        minus = mark is not None and "+" not in mark.group()
        signs = {-1 if minus else 1} if mark else set()
        gap = text[prev:max(prev, first - len(mark.group()) + re.search(r"[-+−–$]", mark.group()).start() if mark else start)]
        signs |= _before(gap, unit, mark is not None) | _side((AFTER if unit else AFTER_COUNT).match(text, m.end()))
        out.append(Figure(("-" if minus else "+" if mark else "") + t, unit, value, half, first, frozenset(signs if value else ())))
        prev = m.end()
    return out


def _same(x: Figure, k: Figure) -> bool:
    """Whether x states the known figure k, or a rounding of it. "$63.0K" for "$63K" is the same figure."""
    return x.unit == k.unit and (abs(x.value - k.value) < 1e-9 * max(1, k.value)
                                 or k.half <= x.half and abs(x.value - k.value) <= min(x.half, 0.1 * k.value) + 1e-9)


def untraced(text: str, facts: str) -> set[str]:
    """Numbers in `text` that are neither in `facts` nor a rounding of one that is, or that state the opposite direction."""
    known = _figures(facts)
    out = set()
    for x in _figures(text):
        near = [k for k in known if _same(x, k)]
        if not near:
            out.add(x.token)
        elif x.signs and not any(x.signs == k.signs for k in near):
            out.add(f"{x.token} (the results do not show it moving in that direction)")
    return out


def _metrics(names) -> frozenset:
    return frozenset(k for n in names for k in LOOSE.get(n, {n}))


def _sentence(text: str, at: int) -> tuple[int, int]:
    start = max((m.end() for m in re.finditer(r"[.!?]\s|[\n;]", text[:at])), default=0)
    end = re.search(r"[.!?]\s|[\n;]", text[at:])
    return start, at + end.start() if end else len(text)


def _named(text: str, at: int, unit: str = "") -> frozenset:
    """Every metric named in the sentence around a figure, leaving out those that could never be written in its unit."""
    names = _metrics(m.lastgroup for m in NAMES.finditer(text, *_sentence(text, at)))
    return names - NOT_MONEY if unit == "$" else names & RATES if unit == "bps" else names


def _stated(text: str, at: int) -> frozenset:
    """The metric a figure is tied to by a verb, as in "orders fell 26.2%". Empty when the tie is looser than that."""
    figure = NUMBER.match(text, at)
    if figure and NAMES.match(text, figure.end() + len(re.match(r"\W*", text[figure.end():]).group())):  # "conversion was up, $3.31 RPV"
        return frozenset()
    start = _sentence(text, at)[0]
    last = None
    for m in NAMES.finditer(text, start, at):
        last = m
    if last is None or last.lastgroup in ("promo", "clearance") or not TIE.fullmatch(text[last.end():at]):  # promo may only be the scope
        return frozenset()
    return _metrics([last.lastgroup])


def misattributed(text: str, facts: list[tuple[str, str | None]]) -> set[str]:
    """Figures given to the wrong metric.

    `facts` pairs a piece of a result with the metric it measures, or None to read that from its own wording.
    A figure is rejected when its sentence names metrics but not the right one, or ties it by a verb to a wrong one.
    Anything looser is let through. Stricter grammar was tried and threw away correct answers without finding a real swap.
    """
    known = []
    for piece, metric in facts:
        masked = NOT_FIGURES.sub(" # ", piece)
        known += [(k, frozenset([metric]) if metric else _named(masked, k.at)) for k in _figures(piece)]
    out, masked = set(), NOT_FIGURES.sub(" # ", text)
    for x in _figures(text):
        near = [m for k, m in known if _same(x, k) and (not x.signs or x.signs == k.signs)]
        if not near or not all(near):
            continue
        named, stated = _named(masked, x.at, x.unit), _stated(masked, x.at)
        said = stated if stated and not any(m & stated for m in near) else named if not any(m & named for m in near) else ()
        if said:
            belongs = sorted({n for m in near for n in m})
            out.add(f"{x.token} (in the results it belongs to {' or '.join(belongs)}, not {' or '.join(sorted(said))})")
    return out


def misplaced(text: str, facts: list[tuple[str, frozenset]]) -> set[str]:
    """Figures given to the wrong row: "Fleece grew 28.9%" when that is Jackets.

    `facts` pairs a piece of a result with the names it belongs to; an empty set means the whole scope, which any sentence
    may quote. A figure is rejected when its sentence names rows but not its own, or ties it by a verb to another one.
    """
    plain = NOT_FIGURES.sub(" # ", text)
    known = [(k, frozenset(n.casefold().replace("'", "") for n in who)) for piece, who in facts for k in _figures(piece)]
    names = sorted({n for _, who in known for n in who}, key=len, reverse=True)
    if not names:
        return set()
    row = re.compile("|".join(r"\b" + re.escape(n).replace("mens", "men'?s") + r"\b" for n in names), re.I)   # "Men's Boots" is "Mens Boots"
    out = set()
    for x in _figures(text):
        near = [who for k, who in known if _same(x, k) and (not x.signs or x.signs == k.signs)]
        if not near or not all(near):
            continue
        right = frozenset().union(*near)
        start, end = _sentence(plain, x.at)
        said = [(m.group().casefold().replace("'", ""), m) for m in row.finditer(plain, start, end)]
        before = [s for s in said if s[1].end() <= x.at]
        tied = before and TIE.fullmatch(re.sub(rf"^\s+(?:{NAMES.pattern})", "", plain[before[-1][1].end():x.at], flags=re.I))
        if said and (not any(n in right for n, _ in said) or tied and before[-1][0] not in right):
            out.add(f"{x.token} (in the results it belongs to {' or '.join(sorted(right))})")
    return out


CAUSE = re.compile(r"\b(?:driven|fuel+ed|boosted|led|helped|lifted) by\b[^.;\n]*\bmargins?\b|\b(?:due to|thanks to|because of)\b[^.;\n]*\bmargins?\b", re.I)


def reconcile(label: str, parts: list[float], whole: float | None, tol: float = 0.005) -> dict:
    total = sum(parts)
    ok = whole is not None and abs(total - whole) <= max(abs(whole) * tol, 0.51)
    return {"label": label, "ok": bool(ok)}
