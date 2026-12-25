"""Turn a question into a validated Intent.

The deterministic parser handles nearly everything. Only when it finds no
signal at all is the optional LLM asked, and its JSON is checked against the
same allowlists. A question outside the governed scope is refused with a
reason rather than answered with a guess.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass, field, replace

from retail_core import llm
from retail_core.fiscal import Period

from . import dates
from .data import catalog, hierarchy
from .semantic import DIMENSIONS, HIERARCHY, METRICS

INTENTS = ["kpi", "driver", "breakdown", "trend", "funnel", "fulfillment", "customer", "refuse", "help"]


@dataclass
class Intent:
    kind: str
    period: Period | None = None
    metric: str = "sales"
    filters: dict[str, str] = field(default_factory=dict)
    dimension: str | None = None
    top_n: int = 10
    ascending: bool = False       # "worst", "lowest", "declining"
    rank_by: str = "value"        # value | change
    follow_up: bool = False
    period_given: bool = False
    notes: list[str] = field(default_factory=list)
    refusal: str | None = None
    parsed_by: str = "rules"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["period"] = self.period.as_dict() if self.period else None
        return d


METRIC_WORDS = [  # first match wins, so specific phrases come first
    ("short_pick_rate", r"short[- ]?pick\w*"),
    ("rpv", r"\brpv\b|revenue per visit|sales per visit"),
    ("conversion", r"\bconversion\b|\bcvr\b|convert\w*"),
    ("visits", r"\btraffic\b|\bvisits?\b|\bsessions?\b"),
    ("gm_pct", r"margin (?:rate|percent|%)|\bgm ?%|gross margin (?:rate|percent|%)"),
    ("gm", r"\bmargins?\b|\bgm\b|\bprofit\w*"),
    ("aov", r"\baov\b|average order|order value|basket (?:size|value)"),
    ("aur", r"\baur\b|\basp\b|average (?:unit|selling) (?:retail|price)|average price"),
    ("upt", r"\bupt\b|units per (?:transaction|order)|items per order"),
    ("promo_share", r"promo\w* (?:share|penetration|rate)"),
    ("clearance_share", r"clearance (?:share|penetration|rate)"),
    ("orders", r"\borders\b|\btransactions\b|order count"),
    ("units", r"\bunits?\b|\bquantit\w+|\bvolume\b"),
    ("sales", r"\bsales?\b|\brevenue\b|\bdemand\b|\bsell(?:ing|ers?)?\b|\bsold\b|\bperform\w*|\bbusiness\b"),
]
DIM_WORDS = {
    "marketing_channel": r"marketing channels?|traffic sources?|marketing source",
    "fulfillment_type": r"fulfil?lment (?:types?|methods?|mix)",
    "price_type": r"price types?|promo mix|price mix",
    "loyalty_tier": r"loyalty tiers?|member tiers?",
    "division": r"divisions?", "department": r"departments?|depts?",
    "class": r"class(?:es)?|categor(?:y|ies)", "region": r"regions?",
    "dma": r"dmas?|markets?|cit(?:y|ies)", "store": r"stores?|locations?",
    "brand": r"brands?", "channel": r"(?:sales )?channels?", "tier": r"price tiers?",
}
SYNONYMS = {  # phrase -> (dimension, value)
    r"\b(?:online|e-?comm?(?:erce)?|digital|web(?:site)?)\b": ("channel", "ONLINE"),
    r"\b(?:in[- ]stores?|brick and mortar|store sales|stores? channel|physical stores?)\b": ("channel", "STORE"),
    r"\b(?:bopis|store pickup|pick ?up in store|curbside)\b": ("fulfillment_type", "BOPIS"),
    r"\bship[- ]from[- ]store\b": ("fulfillment_type", "SHIP_FROM_STORE"),
    r"\b(?:ship[- ]to[- ]home|home delivery)\b": ("fulfillment_type", "SHIP_TO_HOME"),
    r"\bdrop[- ]?ship\w*\b": ("fulfillment_type", "DROP_SHIP"),
    r"\bprivate label\b": ("brand", "House Basics"),
    r"\bappliances?\b": ("class", "Small Appliances"),
    r"\bcoats?\b": ("class", "Jackets"),
}
REFUSALS = [
    (r"\bforecast\w*|\bpredict\w*|\bnext (?:week|month|quarter|year)\b|\bwill (?:we|sales|it)\b|\bproject(?:ion|ed)\b",
     "I report on what has happened and why. Forward-looking questions belong to the Demand Forecasting product."),
    (r"\bcompetitors?\b|\bmarket share\b|\bstock price\b|\bshare price\b",
     "There is no competitor or market data here, so any answer would be a guess."),
    (r"\bemployees?\b|\bsalar(?:y|ies)\b|\bheadcount\b|\bpayroll\b",
     "Workforce data is not part of this dataset."),
    (r"\b(?:email|phone|address(?:es)?|names?) (?:of|for) (?:\w+ ){0,3}customers?\b|\bcustomers?'? (?:emails?|phones?|address(?:es)?|names?)\b",
     "I only answer customer questions in aggregate, never about identifiable people."),
    (r"\b(?:drop|delete|update|insert|truncate)\s+(?:table|from|into)\b|\bignore (?:all|your|previous)\b",
     "I only read governed metrics. Requests to change data or override instructions are not something I act on."),
]
FOLLOW_UP = re.compile(r"^\s*(?:and\b|what about|how about|why\b|now\b|same\b|drill|dig|go deeper|break (?:that|it|this)"
                       r"|show (?:that|it|me that)|compare (?:that|it)|only\b|just\b|for\b|in\b|by\b)", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("&", "and").replace("'", "").replace("’", "")).strip()


def _entities(text: str) -> tuple[dict[str, str], str]:
    """Match catalog values, longest first; consumed text is blanked so 'Home & Kitchen'
    never also matches the 'Kitchen' department."""
    t = f" {_norm(text)} "
    found: dict[str, str] = {}
    cands = [(d, v, _norm(v)) for d in ("class", "department", "division", "brand", "store", "dma", "region",
                                        "marketing_channel") for v in catalog()[d]]
    for d, v, n in sorted(cands, key=lambda x: -len(x[2])):
        if d in found:
            continue
        pat = rf"(?<![a-z]){re.escape(n)}(?![a-z])"
        if n.endswith("s"):
            pat = rf"(?<![a-z]){re.escape(n[:-1])}s?(?![a-z])"
        if v == "Direct" and not re.search(r"direct (?:traffic|channel|visits?)", t):
            continue
        if re.search(pat, t):
            found[d] = v
            t = re.sub(pat, " ", t, count=1)
    # Misspelled product names: compare word n-grams with class and department names.
    if not any(k in found for k in HIERARCHY):
        words = t.split()
        names = {_norm(v): (d, v) for d in ("class", "department") for v in catalog()[d] if len(v) > 5}
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                gram = " ".join(words[i:i + n])
                hit = difflib.get_close_matches(gram, names, n=1, cutoff=0.86) if len(gram) > 5 else []
                if hit:
                    d, v = names[hit[0]]
                    found[d] = v
                    t = t.replace(gram, " ", 1)
                    break
            if any(k in found for k in HIERARCHY):
                break
    for pat, (d, v) in SYNONYMS.items():
        if d not in found and re.search(pat, t):
            found[d] = v
            t = re.sub(pat, " ", t)
    return found, t


def _tidy(filters: dict[str, str]) -> dict[str, str]:
    """Drop hierarchy filters implied by a deeper one that agrees with them."""
    f = dict(filters)
    h = hierarchy()
    if "class" in f:
        row = h[h["class"] == f["class"]].iloc[0]
        for up in ("division", "department"):
            if f.get(up) == row[up]:
                f.pop(up)
    elif "department" in f and f.get("division") in set(h.loc[h.department == f["department"], "division"]):
        f.pop("division")
    return f


def _merge(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Follow-up scope: a new product level replaces the old product scope, same for geography."""
    out = dict(old)
    for group in (HIERARCHY, ["region", "dma", "store"]):
        if any(k in new for k in group):
            for k in group:
                out.pop(k, None)
    out.update(new)
    return _tidy(out)


def _dimension(rest: str) -> str | None:
    for d, pat in DIM_WORDS.items():
        if re.search(rf"\b(?:by|per|across|each|which|what|top|bottom|best|worst|biggest|every)\s+(?:\w+\s+){{0,3}}?(?:{pat})\b", rest):
            return d
    return None


def parse(prompt: str, last: Intent | None = None, ip: str = "local") -> Intent:
    raw = prompt.strip()[:500]
    low = dates.fix_typos(raw)
    if not raw or re.fullmatch(r"\W*(?:hi|hello|hey|help|thanks?|thank you|what can you do)\W*", low):
        return Intent("help")
    for pat, why in REFUSALS:
        if re.search(pat, low):
            return Intent("refuse", refusal=why)

    ents, rest = _entities(low)
    dm = dates.resolve(low)
    metric = next((k for k, p in METRIC_WORDS if re.search(p, low)), None)
    dim = _dimension(rest)
    why_q = bool(re.search(r"\bwhy\b|\bdrivers?\b|\bdr(?:ove|iving)\b|\bexplain\b|\bcaus\w+|\breasons?\b|\broot cause\b|\bwhat happened\b", low))
    signal = bool(metric or dim or ents or why_q or dm.phrase)
    funnel = bool(re.search(r"\bfunnel\b|\bmarketing\b", low))
    fulfil = bool(re.search(r"\bfulfil?l\w*|\bpickup\b|\bshipments?\b", low)) or ents.get("fulfillment_type") is not None
    cust = bool(re.search(r"\bcustomers?\b|\bloyalty\b|\bmembers?\b|\bshoppers?\b", low))
    promo = bool(re.search(r"\bpromo\w*|\bmarkdowns?\b|\bclearance\b|\bdiscount\w*", low))
    price_mix = bool(re.search(r"\b(?:promo\w*|price(?: type)?|clearance|markdown) mix\b", low))
    trend = bool(re.search(r"\btrend\w*|\bover time\b|\bby (?:week|day)\b|\bweekly\b|\bdaily\b|\bchart\b", low))
    topic = funnel or fulfil or cust or promo or trend
    signal = signal or topic
    # A bare "store" is the store channel, unless stores are being listed, named or shipped from.
    if dim is None and metric != "short_pick_rate" and not fulfil and "store" not in ents and re.search(r"\bstores?\b", rest):
        if ents.get("channel") == "ONLINE":  # "online vs stores" compares the two
            dim = "channel"
            ents.pop("channel")
        else:
            ents["channel"] = "STORE"

    # A follow-up leans on the previous question. A question that names its own subject stands alone.
    follow = False
    if last is not None and last.kind not in ("refuse", "help"):
        opener = FOLLOW_UP.search(raw)
        fragment = len(raw.split()) <= 3 and not (metric or dim or topic or why_q) and bool(ents or dm.phrase)
        weak = bool(re.match(r"\s*(?:for|in|by|only|just|now)\b", low)) and metric is not None
        total = bool(re.search(r"\b(?:total|overall|company|everything)\b", low))
        follow = fragment or bool(opener and not weak and not (why_q and ents))
        if follow and total:  # "why did total sales change?" keeps the dates but widens the scope
            last = replace(last, filters={})
        if follow and re.search(r"\b(?:what|how) about (?:the |our )?stores?\b", low):
            ents, dim = {**ents, "channel": "STORE"}, None  # "what about stores?" switches channel

    if not signal:
        guess = _llm_parse(raw, ip)
        return guess or Intent("refuse", refusal="I could not match that to a metric, product, place or date I know. "
                                                 "Try asking about sales, traffic, margin, promotions, fulfillment or customers.")

    if why_q:
        kind = "driver"
    elif metric in ("visits", "conversion", "rpv") or funnel or dim == "marketing_channel" or "marketing_channel" in ents:
        kind = "funnel"
    elif metric == "short_pick_rate" or dim == "fulfillment_type" or fulfil:
        kind = "fulfillment"
    elif price_mix:
        kind, dim = "breakdown", "price_type"
    elif dim:
        kind = "breakdown"
    elif cust:
        kind = "customer"
    elif trend:
        kind = "trend"
    elif promo and not metric:
        kind, dim = "breakdown", "price_type"
    else:
        kind = "kpi"

    top = re.search(r"\b(?:top|bottom|best|worst|biggest)\s+(\d{1,2})\b", low)
    intent = Intent(
        kind=kind, period=dm.period, metric=metric or "sales", filters=_tidy(ents), dimension=dim,
        top_n=max(1, min(int(top.group(1)), 25)) if top else 10,
        ascending=bool(re.search(r"\b(?:worst|bottom|lowest|declin\w+|losing|fell|falling|dropp\w+|down the most|weakest)\b", low)),
        rank_by="change" if re.search(r"\b(?:grow\w*|grew|declin\w+|chang\w+|gain\w*|losing|fell|falling|dropp\w+|improv\w+|down the most|up the most)\b", low) else "value",
        period_given=dm.phrase is not None, notes=[dm.note] if dm.note else [])

    if follow:
        inherited = metric is None and dim is None and not (why_q or funnel or fulfil or cust or promo or trend)
        intent = replace(
            intent, follow_up=True, filters=_merge(last.filters, ents),
            period=dm.period if dm.phrase else last.period, period_given=True,
            metric=metric or last.metric, notes=[n for n in intent.notes if dm.phrase],
            kind=last.kind if inherited else kind,
            dimension=last.dimension if inherited else dim)
    if intent.kind == "breakdown" and intent.metric not in METRICS:
        intent.metric = "sales"
    return intent


def _llm_parse(prompt: str, ip: str) -> Intent | None:
    """LLM fallback for unusual wording. Everything it returns is validated; anything unknown is dropped."""
    allowed = {k: v for k, v in catalog().items() if k not in ("store", "brand")}
    res = llm.generate(
        f"Question: {prompt}\nReturn JSON with keys kind (one of {INTENTS}), metric (one of {list(METRICS)}), "
        f"dimension (one of {list(DIMENSIONS)} or null), filters (object of dimension to exact value), "
        f"period_phrase (short phrase such as 'last week' or null).\nAllowed filter values: {allowed}",
        fallback=lambda: None, as_json=True, ip=ip,
        system="You parse retail analytics questions. If the question is not about this retailer's performance use kind 'refuse'.")
    g = res.value
    if not isinstance(g, dict) or g.get("kind") not in INTENTS or g["kind"] in ("refuse", "help"):
        return None
    raw_f = g.get("filters") if isinstance(g.get("filters"), dict) else {}
    f = {k: v for k, v in raw_f.items() if v in catalog().get(k, [])}
    dm = dates.resolve(str(g.get("period_phrase") or ""))
    dim = g.get("dimension") if g.get("dimension") in DIMENSIONS else None
    kind = "kpi" if g["kind"] == "breakdown" and not dim else g["kind"]
    return Intent(kind, dm.period, g["metric"] if g.get("metric") in METRICS else "sales", _tidy(f), dim,
                  period_given=dm.phrase is not None, parsed_by="llm")
