"""Checks that run on every live answer before a visitor sees it. A problem is returned as a sentence the model can act on."""
from __future__ import annotations

import re

LINKS = {   # project -> (label, page)
    "analyst": ("Analyst Agent", "/analyst/"), "forecast": ("Demand Forecast", "/demand-forecast/"),
    "simulator": ("Discount Simulator", "/demand-forecast/#discount"), "fulfillment": ("Fulfillment Forecast", "/fulfillment-forecast/"),
    "also-bought": ("Also Bought", "/also-bought/"), "next-purchase": ("Next Purchase", "/next-purchase/"),
    "search": ("Category and Search", "/category-search/"), "reports": ("Retail Reports", "/analytics/")}
MAX_CHARS = 1400
SCALE = {"k": 1e3, "m": 1e6, "b": 1e9, "million": 1e6, "thousand": 1e3, "billion": 1e9}
NUMBER = re.compile(r"(?<![\w/.])[$₹]?(\d[\d,]*(?:\.\d+)?)\s?(%|percent\b|million\b|thousand\b|billion\b|[KMB]\b)?", re.I)
WORDS = "two three four five six seven eight nine ten eleven twelve fifteen twenty thirty fifty hundred hundreds dozen dozens decade decades".split()
COUNTED = re.compile(rf"\b({'|'.join(WORDS)})\b(?=(?:\W+\w+)?\W+(?:years?|months?|clients?|customers?|people|engineers?|scientists?|teams?|companies|industries|projects?|models?|stores?))|\b(decades?)\b", re.I)
# A tool or industry I have no delivered work in may only appear in a sentence about how I would deliver there.
WOULD = re.compile(r"\b(?:would|could|can|will|carr(?:y|ies)|appl(?:y|ies)|bring|transfers?|translates?|adapt|extends?|on any|interchangeable)\b|\bI['’]d\b", re.I)
NOT_ON = re.compile(r"\bnot (?:on |in |with )?(?:(?:snowflake|databricks|aws|azure|sap)(?:, | or |, or )?)+", re.I)   # the ones I have confirmed
CLAIM = re.compile(r"\bI(?:['’]ve| have| had)?(?: also| already| successfully)? (?:use[ds]?|built|work(?:ed)?|r[au]n|shipped|deployed|delivered|led|know|managed|developed|implemented)\b([^.;\n]*)|\b(?:my|have|of) (?:\w+ )?experience (?:with|in|on)\b([^.;\n]*)|\bmy [^.;,\n]{0,40}?\b(?:ran|runs?|used?|uses|built|deployed|live[sd]?) (?:on|in|with|for)\b([^.;\n]*)", re.I)
TURN = re.compile(r"\b(?:would|could|can|carr(?:y|ies))\b|['’]d\b", re.I)
NEGATIVE = re.compile(r"\bI (?:have not|haven['’]t|have never|have no\b|do not have|don['’]t have|do not claim|don['’]t claim|did not|didn['’]t|lack|cannot|can['’]t|am not|have only|only have)|\bI['’](?:ve (?:not|never|only)|m not)\b|\b(?:no|without|limited|lack of) (?:\w+ ){0,3}experience\b|\bnot (?:in|part of) (?:the|my) work\b|\bnothing to show\b|\bnot done\b", re.I)
# Things I have not worked with, or that the facts do not mention. They may only appear in a sentence that says so.
UNPROVEN = re.compile(r"\b(aws|amazon web services|azure|sap|s/4hana|abap|snowflake|databricks|spark|pyspark|hadoop|kafka|flink|beam|fivetran|airbyte|nifi|teradata|informatica|synapse|redshift|sagemaker|kubernetes|docker|terraform|"
                      r"pytorch|keras|langchain|langgraph|llamaindex|openai|gpt[\w.-]*|chatgpt|mistral|power ?bi|qlik|dbt|oracle|salesforce|computer vision|robotics|speech recognition|"
                      r"react|node\.?js|java|scala|golang|rust|c\+\+(?!\w)|mlflow|kubeflow|pinecone|supply chain|manufacturing|healthcare|banking|insurance|energy|saas)(?!\w)", re.I)
# A sentence that leans on an industry it does not prove.
VAGUE = re.compile(r"\bmy (?:\w+ ){0,2}(?:experience|background|work|track record) (?:in|with|across) (?:this|that|your|the same) (?:\w+ )?(?:industry|field|sector|domain|space|business)\b", re.I)
FIELDS = {"telecom": re.compile(r"\b(?:telecom\w*|churn|subscribers?|subscriptions?)\b", re.I), "hotels": re.compile(r"\b(?:hotels?|hospitality|bookings?)\b", re.I), "retail": re.compile(r"\b(?:retail\w*|stores?|assortment)\b", re.I)}
# Industries I have not worked in, beyond those in UNPROVEN. My work was in retail, hospitality and telecom.
ELSEWHERE = re.compile(r"\b(?:aviation|airlines?|aerospace|construction|real estate|pharma\w*|biotech\w*|medical|medicine|hospitals?|clinics?|clinical|health ?care|health|financ\w+(?! (?:teams?|leaders?|partners?|stakeholders?)\b)|fintech|banks?|lending|insurers?|legal|law|education|schools?|government|public sector|"
                       r"military|defen[cs]e|automotive|automakers?|agricultur\w*|farming|mining|oil|gas|utilit(?:y|ies)|entertainment|gaming|transport\w*|maritime|railways?|factor(?:y|ies)|manufactur\w+|semiconductors?|chemicals?|crypto\w*|non-?profits?)\b", re.I)
DEPARTMENT = re.compile(r"\b(merchandising|buying|marketing|promotions?|planning),? (?:and )?finance\b|\bfinance,? (?:and )?(?=(?:merchandising|buying|marketing|promotions?|planning)\b)", re.I)   # a team, not an industry
WORKED_IN = re.compile(r"\b(?:I(?:['\u2019]ve| have)?(?: also| already)? (?:worked|work|delivered|consulted)|(?:experience|background|career|clients|projects)) (?:in|from) (?:the )?([\w-]+(?:(?:,? and |, | )[\w-]+){0,3})", re.I)
CONTACT = re.compile(r"[\w.+-]+@[\w-]+\.\w{2,}|https?:|www\.|\blinkedin\b|\bgit" r"hub\b|\+?\d[\d\s().-]{8,}\d", re.I)
CODE = re.compile(r"```|^\s*(?:def|import|from|class|SELECT|function|const|let|#include)\b.*[(;:*=]|\bprint\(|\bconsole\.log", re.M)
PROMISE = re.compile(r"\bI(?:'m| am) available\b|\bI can start\b|\bI (?:will|'ll|can) (?:guarantee|deliver (?:it|this|that) (?:in|by|within))|\bguarantee[ds]?\b|\bmy (?:hourly )?rate\b|\bper hour\b", re.I)
BOAST = re.compile(r"\b(daily|regularly|routinely|every day|experts?|expertise|extensive(?:ly)?|deep experience|proficient|certified|certification|award|world-class|proven track record|many years)\b", re.I)
TODAY = re.compile(r"\b(?:today|currently|now|at present),? I(?:['’]m| am| work)\b|\bI(?:['’]m| am) (?:currently|now|today)\b|\bI(?:['’]m| am) (?:an? |the )?(?:\w+ )?(?:data scientist|analyst|engineer)\b|\bI (?:currently |now )?work (?:at|for)\b|\b(?:my current (?:role|job|employer) is|in my current (?:role|job))\b", re.I)
JUNIOR = re.compile(r"\b(?:workshops?|coursework|(?:one|a) course|I (?:have )?studied|ramp(?:ing)?[ -]up|up to speed|new to me|learning curve|I (?:would|can|will) (?:learn|pick (?:it|them|this|that) up))\b", re.I)
UP = re.compile(r"\b(?:rose|raised|increas\w*|grew|higher|gain\w*)\b", re.I)
DOWN = re.compile(r"\b(?:reduc\w*|cut|fell|drop\w*|lower\w*|decreas\w*|declin\w*)\b", re.I)
PROPER = re.compile(r"(?<![.!?:*] )(?<!^)(?<![\w*/-])([A-Z][\w&'’.+-]*\w)")
PLAIN = set("i i'd i've i'm ai ml api apis etl elt kpi kpis roi llm llms rag qa ab sql csv english".split())
NOT_A_PERSON = re.compile(r"\b(?:in|from|by) (?:the|my) facts\b|\bnot given here\b", re.I)
EMPLOYED = re.compile(r"\b(?:work(?:ed|ing)?|employ(?:ed|er)|clients?|joined|hired)\b[^.\n]{0,20}?\b(?:at|for|by|with|like|is|was)\s+(?:the\s+)?([A-Z][\w&'.-]+)")


# "I haven't shared how long it took": an honest gap, up to the end of its clause.
GAP = re.compile(r"\b(?:I (?:have not|haven['\u2019]t) (?:shared|published|said)|(?:that|this)(?: detail| part)? (?:is not|isn['\u2019]t) something I (?:have shared|share)(?: here)?)\b(?:(?! (?:but|though|so|because|since)\b| and (?:I|my|the|it|we|our|they)\b)[^.,;:!?\n]){0,90}[.,;]?", re.I)

# ---- what I did, owned and why: claims with no number or name to check, so they are compared with the cited facts ----
ALONE = re.compile(r"\b(?:single[- ]?handed(?:ly)?|by myself|on my own|all by me|solely|solo|(?:the )?sole \w+|I (?:alone|personally)|(?:was|am) the only|every (?:single )?line|(?:all|most) (?:of )?the code|entire(?:ly)?|from scratch|end[- ]to[- ]end|without (?:a|any|my) (?:team|help))\b|\bI \w+(?: \w+){0,6} myself\b"
                   r"|\bI (?:built|wrote|did|made|designed|created|developed|coded)\b[^.,]{0,12}?\b(?:the (?:whole|full|complete)|all of|all the|everything)\b", re.I)
END_TO_END = re.compile(r"\bend[- ]to[- ]end\b", re.I)
OWNED = re.compile(r"(?:\bI|['\u2019]ve|\b(?:have|and|also|then)) (?:(?:fully|solely|personally|also) )?owned\b|\bI (?:was (?:solely |fully |personally )?(?:responsible|accountable|in charge))\b|\bI had (?:full|sole|complete) (?:ownership|responsibility)\b", re.I)
_CREW = r"(?:my|the|our) (?:team|engineers|data scientists|data engineers)"
_TOOK = r"(?:\w+ ){0,2}?(?:handled|built|wrote|did|focused|took|ran|worked|covered|designed|coded)"
SPLIT = re.compile(rf"\b{_CREW} {_TOOK}\b.*\b(?:and|while|but) I {_TOOK}\b|\bI {_TOOK}\b.*\b(?:and|while|but) {_CREW} {_TOOK}\b", re.I)
HABIT = re.compile(r"\b(?:always|every (?:morning|sprint|client|customer|project|team|release)|each (?:sprint|client|project))\b", re.I)
OFTEN = re.compile(r"\b(?:daily|nightly|hourly|weekly|biweekly|monthly|quarterly|(?:every|each) (?:hour|day|week|month|quarter))\b", re.I)
_WHO = r"\b(?:I|we|my team|our team|the team)(?:['\u2019]ve)?(?: \w+){0,2}"
PICKED = rf"{_WHO} (?:chose|picked|selected|preferred|switched|moved|decided|went|opted)\b"
CHOSE = rf"{_WHO} (?:chose|picked|selected|used|preferred|switched|moved|dropped|replaced|decided|went|opted|built|shipped|changed|kept|adopted)\b"
REASON = re.compile(rf"({CHOSE}.*?)(?:\b(?:because|due to|thanks to|so that|the reason|for (?:its|their)|as (?:it|they) (?:was|were|is|are|had|gave))\b|\bsince (?!\d))(.*)|({PICKED}[^:]*):(.*)", re.I)
REASON_FIRST = re.compile(rf"^(?:because |since )?((?:it|they|the|that)\b.*?),? so ({CHOSE}.*)", re.I)
BECAUSE_FIRST = re.compile(rf"^(?:because|since(?! \d))\s+(.*?),\s*({CHOSE}.*)", re.I)
REASON_TO = re.compile(rf"({PICKED}.*?)\b(?:for|to)\s+((?:\w+ ){{0,4}}?(?:fast|quick|speed|cheap|low|latency|cost|sav|scal|accura|reliab|eas[iy]|simpl|better|best|secur|reduc|cut|improv|avoid|performan).*)", re.I)   # "to keep latency low"
PRAISE = re.compile(r"^(?:it|they|that|this)\b.{0,20}\b(?:was|were|had|gave|offered|cost)\b.*\b(?:cheap|fast|quick|accura|best|better|simpl|eas[iy]|reliab|scal|strong|lower|less|fewer)", re.I)   # "I chose X. It was the cheapest."
CAUSE = re.compile(r"\b(?:cut|reduced|lowered|improved|raised|increased|brought|reached|got)\b.*?\d.*?\b(?:by|through|thanks to|because of|after)\s+((?:\w+ing|better|more|new|stronger)\b.*)"
                   r"|\b(?:cut|reduced|lowered|improved|raised|increased|brought|reached|got)\b.*?\d.*?\b(?:through|thanks to|because of|due to)\s+((?!\d).*)"
                   r"|^(?:by|through|thanks to|because of|due to)\s+((?!\d).*?),.*\b(?:cut|reduced|lowered|improved|raised|increased|brought|reached|got)\b.*\d"
                   r"|\b(?:cut|reduced|lowered|improved|raised|increased|brought|reached|got|fell|dropped|rose|went)\b.*?\d.*?\b(?:once|when|after) (?:I|we|the team|my team) (.*)", re.I)
TOOL = re.compile(r"\b(?:bigquery|gemini|vertex ai|google cloud|fastapi|airflow|dataform|looker|tableau|copilot|xgboost|lightgbm|prophet|python|claude|llama|hive|presto|cassandra|svd|tensorflow|two-tower|association rules)\b", re.I)
COMMON = set("about after also answer another because been before being both code could does done each from have help here into just like made make many more most much need only other over same some such than that their them then there these they thing this those through time very want well were what when where which while will with work would your result results team teams model models data project projects mine used using built build".split())


def _content(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in COMMON}


def _shared(said: str, source: str) -> float:
    """How much of what a clause says is in the source, from 0 to 1."""
    words = _content(said)
    return len(words & _content(source)) / len(words) if words else 1.0


def unbacked(text: str, cited: list[dict]) -> str | None:
    """A claim about what I did, how or why that the cited facts do not carry. It compares words, so it catches the plain
    cases and not every one: see the known limits in web/tests/test_ask_me.py."""
    source = "\n".join(f["text"] for f in cited)
    whys = [f["text"] for f in cited if f.get("why")]
    before = ""
    for s in sentences(GAP.sub(" ", text)):
        past = re.sub(r"^\W*if\b[^,]*,?", "", TURN.split(s)[0], flags=re.I)   # what follows "if" or "would" is advice, not a claim
        past = re.sub(r"[,\s]*(?:\b(?:and|but|so)\s+)?\b(?:I|my(?: [\w-]+){1,3})\s*$", "", past)
        if re.search(r"\bI(?:['\u2019]ve)? le(?:a)?d\b", past) and "to a working product" in source:
            past = END_TO_END.sub(" ", past)   # the approved description of how I lead, not a claim to have done it all
        if (m := ALONE.search(past)) and m[0].lower() not in source.lower():
            return f'"{m[0]}" is not in the facts; say that I led data science and data engineering teams and did the work, then one practice or result from the facts'
        if SPLIT.search(past):
            return "do not split the work into my part and the team's part; say that I led the teams and did the work"
        if OWNED.search(past):
            return "the facts do not say what I owned; say that I led data science and data engineering teams and did the work, then one practice or result from the facts"
        m = REASON.search(past)
        n = None if m else REASON_FIRST.search(past) or BECAUSE_FIRST.search(past)
        why = (m[1] or m[3], m[2] or m[4] or "") if m else (n[2], n[1]) if n else (m[1], m[2]) if (m := REASON_TO.search(past)) else (before, past) if before and PRAISE.search(past) else None
        before = past if re.search(PICKED, past, re.I) else ""
        if why and re.search(r"\b(?:and|but) (?:kept|shipped|dropped|changed|chose|picked)\b", why[0], re.I):
            why = (re.split(r"\b(?:and|but) (?=(?:kept|shipped|dropped|changed|chose|picked)\b)", why[0], flags=re.I)[-1], why[1])   # the reason belongs to the last thing done
        if why and not any({t.lower() for t in TOOL.findall(why[0])} <= {t.lower() for t in TOOL.findall(w)} and _shared(why[1], w) >= 0.5 for w in whys):
            return "no cited fact gives that reason for my choice; cite the fact that does, or say that I have not shared why"
        if (m := CAUSE.search(past)) and _shared(next(g for g in m.groups() if g), "\n".join(f["text"] for f in cited if numbers(s) & numbers(f["text"]))) < 0.5:
            return "no cited fact says that this caused the result; state the result without a cause"
        if m := OFTEN.search(re.sub(r"\byour [\w-]+", " ", past, flags=re.I)):
            rest = past.replace(m[0], " ")
            if not any(m[0].lower() in f["text"].lower() and _shared(rest, f["text"]) >= 0.4 for f in cited):
                return f'no cited fact says "{m[0]}" about this; do not say how often it happens'
        if re.search(r"\bI\b|\bmy\b", past, re.I) and not s.rstrip().endswith("?"):
            if (m := HABIT.search(past)) and m[0].lower() not in source.lower():
                return f'"{m[0]}" is not in the facts you cited; do not say how often I do something'
            if len(_content(past)) >= 4 and _shared(past, source) < 0.3:
                return f'the cited facts do not say this: "{s.strip()[:120]}". Cite the fact that does, or say that I have not shared it'
    return None


def numbers(text: str) -> set[str]:
    """Each number in one form, so $1M+, 1 million and 1,000,000 agree, while 5 and 5% do not."""
    text = re.sub(r"S/4HANA|^\s*\d+[.)]\s", " ", text, flags=re.M | re.I)
    out = set()
    for value, unit in NUMBER.findall(text):
        unit = unit.lower()
        amount = float(value.replace(",", "")) * SCALE.get(unit, 1)
        out.add(f"{amount:g}" + ("%" if unit in ("%", "percent") else ""))
    return out


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())}


PERIOD = re.compile(r"\b(?:annual(?:ly)?|yearly|quarterly|monthly|weekly|daily|hourly|average|mean|median)\b", re.I)
RATED = re.compile(rf"({PERIOD.pattern})(?:\s+\w+){{0,3}}?\s+(?:accura|error)", re.I)


def _said(s: str) -> list[str]:
    """What a sentence claims was done, up to the point where it turns to what would be done."""
    parts = re.split(r"(?:,\s*|\s+)(?:and|but|while|so)\s+(?=(?:I|my)\b)", s)
    return [TURN.split(next((g for g in m.groups() if g), ""))[0] for p in parts for m in CLAIM.finditer(p)]


def _twisted(s: str, holders: list[dict]) -> str | None:
    """A right number with its meaning turned round: an error rate for an accuracy, or a rise for a fall."""
    facts = " ".join(f["text"] for f in holders)
    error, right = re.search(r"\berrors?\b", s, re.I), re.search(r"\baccura", s, re.I)
    if error and not right and not re.search(r"\berrors?\b", facts, re.I):
        return "error"
    if right and not error and not re.search(r"\baccura", facts, re.I) and re.search(r"\berrors?\b", facts, re.I):
        return "accuracy"
    for word in {w.lower() for w in PERIOD.findall(s)}:
        if not re.search(rf"\b{word}", facts, re.I):
            return word
    for m in RATED.finditer(s):
        if m[1].lower() not in {x[1].lower() for x in RATED.finditer(facts)}:
            return f"{m[1]} accuracy or error"
    if UP.search(s) and not DOWN.search(s) and DOWN.search(facts) and not UP.search(facts):
        return "it went up"
    if DOWN.search(s) and not UP.search(s) and re.search(r"\+\d|\b(?:gain|added|improved)\b", facts) and not DOWN.search(facts):
        return "it went down"
    return None


def _strangers(s: str, vocabulary: set[str]) -> list[str]:
    """Names in a sentence that no fact mentions: a tool, a client or a place."""
    names = (re.sub(r"['’]s$", "", w).strip(".") for w in PROPER.findall(s))
    return [w for w in names if w.lower() not in vocabulary | PLAIN and not all(p.lower() in vocabulary | PLAIN for p in re.split(r"[-/.]", w) if p)]


def _other_field(s: str, holders: list[dict], beside: list[dict] = ()) -> str | None:
    """The industry a sentence names, when every fact behind its number is from another one. The visitor's own does not count.

    "In hospitality, I reduced churn" names two; what follows "in" must belong to a number in the sentence (`beside`: all of them)."""
    s = re.sub(r"\b(?:your|carr(?:y|ies) over to|appl(?:y|ies) to)(?: [\w-]+){1,2}", " ", s, flags=re.I)
    named = {k for k, rule in FIELDS.items() if rule.search(s)}
    def of(facts):
        return {k for f in facts if f["kind"] == "real" for k in FIELDS
                if not f.get("project") or k == (f["project"] if f["project"] in FIELDS else "retail") or FIELDS[k].search(f["text"])}   # a total has no project and spans them all
    real, every = of(holders), of([*holders, *beside])
    placed = {k for k, rule in FIELDS.items() if re.search(rf"\bin (?:the )?{rule.pattern}", s, re.I)}
    return ", ".join(sorted(placed - every or named)) if real and (placed - every or (named and not named & real)) else None


def problem(text: str, cited: list[dict], everything: list[dict]) -> str | None:
    """None when the answer can be shown."""
    if not text.strip():
        return "the answer is empty"
    if len(text) > MAX_CHARS:
        return "the answer is too long; keep it under 130 words"
    whole, text = text, GAP.sub(" ", text)   # one honest gap is fine; what is around it still has to pass
    if len(GAP.findall(whole)) > 1:
        return "say only once that a detail is not shared"
    if any(UNPROVEN.search(m[0]) or ELSEWHERE.search(m[0]) for m in GAP.finditer(whole)):
        return "do not hint at a tool or industry by saying that it is not shared; say what my work was in"
    allowed, words = {n for f in everything for n in numbers(f["text"])}, {w.lower() for f in everything for w in re.findall(r"[A-Za-z][\w&'-]*", f["text"])}
    for m in GAP.finditer(whole):   # saying that something is not shared must not give it away
        if numbers(m[0]) - allowed or COUNTED.search(m[0]) or _strangers(m[0], words) or EMPLOYED.search(m[0]) or any(re.search(rf"\b{f['id']}\b", m[0]) for f in everything):
            return "say only that the detail is not shared, without a name, a number or any part of it"
    if CONTACT.search(whole):
        return "never give contact details, links or outside sites"
    if whole != text and not re.search(r"\w", text):
        return None
    if not cited:
        return "cite the ids of the facts used"
    if any(re.search(rf"\b{f['id']}\b", text) for f in everything):
        return "never write fact ids in the text"
    if CODE.search(text):
        return "never write code"
    if PROMISE.search(text):
        return "never promise price, dates, availability or a result"
    if NOT_A_PERSON.search(text):
        return "speak as a person; do not mention the facts or say that something is not given here"
    source = "\n".join(f["text"] for f in cited)
    if NEGATIVE.search(text):
        return "do not list what I have not done; say the closest thing I have delivered and how I would deliver this, without claiming that I have done it"
    if TODAY.search(text):
        return "do not state a current job, title or employer; say that I lead AI, machine learning and data science solutions, and what I have delivered"
    if JUNIOR.search(text):
        return "do not mention workshops, courses, learning or ramping up; say that I deliver the same work on their platform"
    if VAGUE.search(text):
        return "do not claim experience in their industry; name the industry the work was in"
    known = numbers(source)
    for s in sentences(text):
        boast = BOAST.search(s)
        if boast and boast[0].lower() not in source.lower():
            return f'"{boast[0]}" is not in the facts you cited; remove it'
    for s in sentences(text):
        for n in numbers(s) - known:
            return f"the number {n} is not in the facts you cited; cite its fact or remove it"
        for n in numbers(s):
            holders = [f for f in cited if n in numbers(f["text"])]
            if not any(_stems(s) & _stems(f["text"]) for f in holders):
                return f"say what the number {n} measures, in the words of its fact"
            if field := _other_field(s, holders, [f for f in cited if numbers(s) & numbers(f["text"])]):
                return f"the fact behind {n} is not from {field}; name the industry it came from"
            if holders and (wrong := next(filter(None, (_twisted(part, holders) for part in re.split(r",\s|;\s|\s(?:and|but|while)\s", s) if n in numbers(part))), None)):
                return f"the fact behind {n} does not say {wrong}; describe it the way the fact does"
            if all(f["kind"] == "demo" for f in holders) and not re.search(r"\b(demo|sample|invented)", text, re.I):
                return "say that this figure comes from a demo on invented data"
    for s in sentences(text):   # the missing-products result: tracked sales, not proven extra revenue, and an estimate stays one
        if "1e+06" in numbers(s) and (not re.search(r"\btracked\b", s, re.I) or re.search(r"\b(?:revenue|incremental\w*|added|adding|extra|additional|lift)\b", s, re.I)):
            return 'the $1M is "approximately $1M in tracked online sales after identified products went live"; never call it revenue, added or incremental'
        if "20000" in numbers(s) and not re.search(r"\bestimat", s, re.I):
            return "the $20K daily opportunity was estimated; say so in that sentence"
    for s in sentences(text):   # the parts of the total belong to several projects, never to one
        if "7e+06" in numbers(s) and bool(re.search("forecast", s, re.I)) != bool(re.search("analyst", s, re.I)):
            return "the $7M comes from the forecasts and the AI analyst together; never credit it to one of them"
        if "8.8e+06" in numbers(s) and re.search("telecom", s, re.I):
            return "nearly all of the $8.8M is from retail; do not spread it across industries"
        if "8.8e+06" in numbers(s) and not re.search(r"1\.8|\b7\s?M|\ball my work|across", s) and re.search(r"\b(analyst|forecasts?|forecasting|recommendations?|simulator|hotels?|hospitality|telecom)\b", s, re.I):
            return "the $8.8M is the total of all my work; never credit it to one project or industry"
        if re.search("persona", text, re.I) and numbers(s) & {"1850", "21%", "4.2%", "12"} and not re.search(r"analyst(?! agent and)", s, re.I):
            return "the test results and response time belong to the AI analyst, not the marketing persona; name the AI analyst in that sentence"
    for m in COUNTED.finditer(text):
        if not re.search(rf"\b{m[0]}\b", source, re.I):
            return f'"{m[0]}" is a count that is not in the facts you cited; remove it'
    if re.search(r"\b\d+\s?\+?[\s-]*(?:years?|yrs?)\b|\b(?:years|yrs|decades?)\b|\b\w+-years?\b", text, re.I):
        return "do not state a number of years; say since 2015"
    if re.search(r"8\.8\s?(?:M\b|million)", text) and not re.search(r"measured and modeled", text, re.I) and "R2" not in {f["id"] for f in cited}:
        return 'write "measured and modeled" beside $8.8M'
    vocabulary = {w.lower() for f in everything for w in re.findall(r"[A-Za-z][\w&'-]*", f["text"])}
    done = {w.lower() for f in everything if f["kind"] == "real" for w in re.findall(r"[A-Za-z][\w&'-]*", f["text"])}
    for s in sentences(text):
        plain = DEPARTMENT.sub(" ", s)
        m = ELSEWHERE.search(plain)   # fine as the visitor's business or as future work, never as something I did
        away = m[0] if m and (any(ELSEWHERE.search(part) for part in _said(plain)) or not (WOULD.search(s) or re.search(r"\byou(?:rs?)?\b", s, re.I))) else None
        for m in WORKED_IN.finditer(s) if not away else ():
            away = next((w for w in re.findall(r"[\w-]{4,}", TURN.split(m[1])[0]) if w.lower() not in done | {"both", "many", "several", "these", "those", "production", "which", "where", "that", "with"}), None) or away
        if away:
            return f'do not say that I have worked in "{away}"; my work was in retail, hospitality and telecom, and I would deliver the same there'
        s = NOT_ON.sub("", s)
        hit = UNPROVEN.search(s)
        for part in _said(s) if hit else ():
            if claimed := UNPROVEN.search(part):
                return f'do not say that I have used or worked in "{claimed[0]}"; say what I have delivered and how I would deliver there'
        if hit and not WOULD.search(s):
            return f'say how I would deliver on "{hit[0]}", without implying that I have used it'
        strange = _strangers(s, vocabulary)
        said = [w for part in _said(s) for w in _strangers(" " + part, vocabulary)]
        if said or (strange and not WOULD.search(s)):
            return f'"{(said or strange)[0]}" is not in the facts; never name a tool, client or employer that they do not'
        named = EMPLOYED.search(s)
        if named and not UNPROVEN.match(named[1]) and named[1].lower().strip(".") not in vocabulary:
            return "never name an employer or client, and never confirm or deny one"
    return None
