"""What a visitor can check for themselves. The demos publish their own results; production results are not public.

A question about evidence gets approved text that names the page, so a production figure is never offered as something to inspect.
"""
from __future__ import annotations

import re

WORK_PAGE = {"label": "The demo's test result", "href": "/work/#decisions", "line": "Under \u201cThe calls I made\u201d: right on 47 of 60 tries. Sample data."}
WHERE = "on the Work page, under \u201cThe calls I made\u201d"
ANALYST = (f"The public test result is {WHERE}: the Analyst Agent demo was right on 47 of 60 tries (78%), on questions it had never seen. To inspect an answer yourself, open the demo and look at the SQL behind it. Both use invented data.", ["M4", "M8"], "analyst")
BOTH = (f"They are two separate tests. The public demo was right on 47 of 60 tries (78%), on invented data, and that result is {WHERE}. In production, I cut the AI analyst's error rate from 21% to 4.2% on 1,850 labeled questions; that test is not public.", ["M4", "R6", "M8"], "analyst")
PRIVATE = (f"That test was of the production system and is not public: 1,850 labeled questions, with the error rate cut from 21% to 4.2%. What you can check is the demo's own result, 47 of 60 tries (78%) on invented data, {WHERE}.", ["R6", "M4", "M8"], "analyst")
DEMOS = {   # project -> its words, and what its own page shows
    "next-purchase": (r"next[- ]purchase|repeat (?:buyers?|customers?)", "Open the **Next Purchase** demo, which shows its test: 41.5% of returning members bought something suggested, against 37.6% for a bestseller list. That is on invented data.", ["M3", "M8"]),
    "also-bought": (r"also[- ]bought|recommend\w*|bundles?", "Open the **Also Bought** demo, which shows its test: the model finds a later purchase 16.5% of the time and a plain bestseller list gets 17.1%. That is on invented data.", ["M10", "M8"]),
    "forecast": (r"demand|(?<!fulfillment )(?<!shipment )forecast\w*", "Open the **Demand Forecast** demo, which shows each model's error beside a seasonal baseline. That is on invented data.", ["M1", "M8"]),
}
OTHERS = re.compile(r"\b(?:search|fulfil+ment|shipments?|simulator|discount|reports?|persona|hotels?|telecom|churn|vendor|a/b|revenue|\$?8\.8\w*|\$?7 ?m\b|\$?1\.8\w*)\b", re.I)
PRODUCTION = re.compile(r"\b(?:production|at work|for work|work (?:system|version|analyst|one)|(?:real|live|actual|internal) (?:system|users?|version|analyst|deployment|business|company|one)|(?:your|the) (?:employer|company|job)|people (?:\w+ )?used|(?:staff|leaders|colleagues|employees|teams) (?:\w+ )?used)\b|1,?850|\b4\.2\b|\b21 ?%", re.I)
PUBLIC = re.compile(r"\b(?:public(?:ly)?|published|demos?|sample|(?:this|your|the) (?:site|website|portfolio|page)|(?:on|from) here|here|online|(?:my|our)sel(?:f|ves)|78 ?%|47 (?:of|out of|/) ?60)\b|47/60", re.I)
LOOK = re.compile(r"\b(?:inspect|look(?:ing)?(?: at| into| for)?|see|open|examine|check|verify|confirm|reproduce|explore|review|audit|read|find|browse|show me|point me|where|link|click)\b", re.I)
TESTED = re.compile(r"\b(?:evaluat\w*|accura\w*|test(?:s|ed|ing)?|measur\w*|scor\w*|benchmark\w*|error rates?|reliab\w*|evidence|proof|prove[sn]?|(?:how (?:good|well|often))|correct(?:ness)?|(?:gets? |was |is |are )(?:it |things |answers )?right|results?|track record)\b|4\.2 ?%|78 ?%|47 (?:of|out of) 60|47/60|1,?850|\b21 ?%", re.I)
AGAINST = re.compile(r"\b(?:compar\w*|versus|vs\.?|same|difference|differ\w*|equal|equivalent|match\w*|as the|apply|applies|represent\w*|better|worse|both|between|instead of|stand in for)\b", re.I)
SAME = re.compile(r"\b(?:same|equal|equivalent|as the|apply|applies|represent\w*|stand in for|cite|quote|use (?:that|it|this))\b", re.I)
YES_NO = re.compile(r"^\W*(?:(?:so|and|but|ok|okay|then|wait)\W+)*(?:is|are|was|were|can|could|does|do|did|should|would|may|might)\b", re.I)
IT = re.compile(r"\b(?:that|this|it|those|these|them|the (?:number|figure|score|result|test|claim|percentage)s?)\b", re.I)
CAN_I = re.compile(r"\b(?:where|how (?:can|do|would|could) (?:i|we)|can (?:i|we)|could (?:i|we)|is (?:that|this|it|there)|are (?:those|these|they)|got|any|show me|point me|link)\b", re.I)
CHECK_IT = re.compile(r"\b(?:check|see|verify|confirm|find|look|inspect|reproduce|written|published?|public(?:ly)?|documented|evidence|proof|source|link|shown|audit)\b", re.I)
THEIRS = re.compile(r"\b(?:our|my) (?:own )?(?:[\w-]+ ){0,2}(?:forecast\w*|models?|data|analyst|system|dashboards?|numbers?|results?|accuracy|reports?|site|website|product)\b|\byou (?:test|check|review|audit|evaluate) (?:our|my)\b", re.I)
HOW_I = re.compile(r"^\W*(?:how|why|what) (?:do|did|would|was|were)(?:n't)? (?:you|it|they|the)\b(?!.*\b(?:public\w*|demos?)\b)", re.I)   # how I test, not where to see it
THE_PUBLIC = re.compile(r"\b(?:public|published) \w+|\bdemos?\b", re.I)
SHOW_ME = re.compile(r"\b(?:where|how) (?:can|could|would|do|should|might) (?:i|we)\b|\b(?:can|could|may) (?:i|we)\b|\b(?:show|point) (?:me|us)\b", re.I)
DEMO_SAID, WORK_SAID = re.compile(r"47 of 60|78%"), re.compile(r"1,850|4\.2%|21%")
A_RESULT = re.compile(r"\d")


def _which(text: str) -> str | None:
    """The project a question names. The analyst when it names none, and None for one whose demo publishes no test."""
    if re.search(r"\banalyst\b", text, re.I):
        return "analyst"
    named = next((p for p, (words, *_) in DEMOS.items() if re.search(rf"\b(?:{words})", text, re.I)), None)
    return named or (None if OTHERS.search(text) else "analyst")


def _pair(question: str) -> tuple[str, list[str], str]:
    text, ids, project = BOTH
    return ("No, they" + text.removeprefix("They") if YES_NO.search(question) and SAME.search(question) else text), ids, project


def answer(question: str, history: list[dict] | None = None) -> tuple[str, list[str], str] | None:
    """The approved reply to a question about checkable evidence: text, facts and the project, or None for any other question."""
    if len(question) > 300 or THEIRS.search(question):
        return None
    last = (history or [{}])[-1]
    before, said = last.get("question", ""), last.get("answer", "")
    work, public, tested = PRODUCTION.search(question), PUBLIC.search(question), TESTED.search(question)
    project = _which(question)
    follows = len(question) < 130 and bool(said) and bool(IT.search(question) or not (tested and project and re.search(r"\banalyst\b", question, re.I)))
    if follows and project == "analyst" and not re.search(r"\banalyst\b", question, re.I) and A_RESULT.search(said):   # what "that" points to
        on_demo, on_work = DEMO_SAID.search(said), WORK_SAID.search(said)
        if on_demo or on_work:
            if (work and not on_work or public and not on_demo and not LOOK.search(question) or on_demo and on_work) and (AGAINST.search(question) or SAME.search(question) or work):
                return _pair(question)
            if CAN_I.search(question) and CHECK_IT.search(question):
                return ANALYST if not work and (on_demo and not on_work or THE_PUBLIC.search(question)) else PRIVATE
        elif IT.search(question) and CAN_I.search(question) and CHECK_IT.search(question) and not (public and re.search(r"\bdemos?\b", question, re.I)):
            if re.search(r"\b(?:demo|invented data)\b", said, re.I) or re.search(r"\b(?:chats|30 days|haven['\u2019]t shared)\b", said, re.I):
                return None
            other = next((p for p, (words, *_) in DEMOS.items() if re.search(rf"\b(?:{words})", f"{before} {said}", re.I)), None)
            if other:
                return f"That figure is from production, and its test is not public. {DEMOS[other][1]}", DEMOS[other][2], other
            return "That figure is from my production work, and the data behind it is not public. The demos on this site run on invented data, so you can inspect how the work is done there, not that number.", ["T10", "M8"], ""
    if not tested or HOW_I.search(question) and not (work and public):
        return None
    if project and project != "analyst":
        return (DEMOS[project][1], DEMOS[project][2], project) if public and LOOK.search(question) and not work else None
    if not project:
        return None
    if work and (public and not re.search(r"\b(?:here|on (?:this|your|the) \w+|public(?:ly)?)\b", question, re.I) or public and AGAINST.search(question)):
        return _pair(question)
    if work:
        return PRIVATE if LOOK.search(question) and (CAN_I.search(question) or public) else None
    if SHOW_ME.search(question) and LOOK.search(question):
        return ANALYST
    return ANALYST if public and (LOOK.search(question) or re.search(r"\bdemos?\b|\bpublic\b|\b78\b|\b47\b", question, re.I)) else None


def misplaced(question: str, text: str, history: list[dict] | None = None) -> bool:
    """A live answer that gives a production figure to someone asking about what is public."""
    return bool(WORK_SAID.search(text) and not DEMO_SAID.search(text) and PUBLIC.search(question) and LOOK.search(question) and not PRODUCTION.search(question))


def links(project: str, usual: list[dict]) -> list[dict]:
    return [WORK_PAGE, *usual] if project == "analyst" else usual
