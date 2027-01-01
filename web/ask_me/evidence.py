"""Which system a question about results means, and the approved evidence for it.

The public demos publish their own results. What ran at work is not public. Live, the model says which one is meant,
from the newest message and the conversation (see `RULES`). Without it, `read` goes by the wording. Both end in `reply`,
so a figure, what it measures and where it comes from always arrive together, and none of it is the model's wording.
"""
from __future__ import annotations

import re

SYSTEMS = ["none", "demo", "workplace", "both", "unclear"]
PROJECTS = ["analyst", "forecast", "also-bought", "next-purchase", "value", "other"]
WANTS = ["score", "use", "look"]
SCHEMA = {"type": "object", "required": ["system", "project", "wants"], "propertyOrdering": ["system", "project", "wants"], "properties": {
    "system": {"type": "string", "enum": SYSTEMS}, "project": {"type": "string", "enum": PROJECTS}, "wants": {"type": "string", "enum": WANTS}}}
RULES = """Fill in "evidence" first. There are two versions of my work: the public demo on this site, and the system people used at work.
- system is "none" unless the message asks one of these: how good the AI analyst or a demo is or was (test, accuracy, errors, score, benchmark); who used the AI analyst or how fast it was; or where a result, test, error table, breakdown or report can be seen, opened, checked or rerun. How something was built, why, by whom, what caused a change, the accuracy of my past forecasts, and what a demo's money figure means are "none".
- Otherwise say which version they mean: "demo" for the public one, whatever they call it (sandbox, sample, online version, the one here); "workplace" for the one used at my job (real, production, internal, day job), and for my own past results when nothing points to the demo; "both" when they compare the two.
- Their newest words decide. A switch ("and at work?", "back to the real one") or an exclusion ("ignoring the demo", "not the work system") overrides the earlier topic. Otherwise "it" and "that" mean what my last answer was about.
- Use "unclear" only when the conversation covered both and the message could mean either. If my last answer asked which one they mean, their reply settles it, and they still want what they asked before that.
- project: "analyst" (the AI analyst), "forecast" (demand), "also-bought" (recommendations, the A/B test), "next-purchase", "value" (the $8.8M), or "other". wants: "score" for how good, "use" for who used it or how fast, "look" for where to see, open, check or rerun it."""

WORK_PAGE = {"label": "The demo's test result", "href": "/work/#decisions", "line": "Under \u201cThe calls I made\u201d: right on 47 of 60 tries. Sample data."}
WHERE = "on the Work page, under \u201cThe calls I made\u201d"
_DEMO = ["M4", "M8"]
DEMO_SCORE = (f"The public Analyst Agent demo was right on 47 of 60 tries (78%), on questions it had never seen. It runs on invented data, and you can see the result {WHERE}.", _DEMO)
DEMO_LOOK = (f"The public test result is {WHERE}: the Analyst Agent demo was right on 47 of 60 tries (78%), on questions it had never seen. To inspect an answer yourself, open the demo, which runs on invented data, and look at the SQL behind it.", _DEMO)
DEMO_RERUN = (f"The steps to rerun that test are not published here. You can open the Analyst Agent demo, ask it a question and check the SQL behind the answer. Its test result, 47 of 60 tries (78%) on invented data, is {WHERE}.", _DEMO)
DEMO_REPORT = (f"This site links no code repository or fuller test report. The public result is {WHERE}: the Analyst Agent demo was right on 47 of 60 tries (78%) on invented data. The demo itself shows the SQL behind each answer.", _DEMO)
WORK_SCORE = ("At work, I cut the AI analyst's error rate from 21% to 4.2%, tested on 1,850 labeled questions. That test is not public.", ["R6"])
WORK_USE = ("At work, 72+ people used the AI analyst, 25+ of them business leaders, and answers typically took under 12 seconds. I cut its error rate from 21% to 4.2%, tested on 1,850 labeled questions.", ["R5", "R6"])
WORK_SPEED = ("At work, the AI analyst typically answered in under 12 seconds, to questions that used to take 2 to 3 days. 72+ people used it, 25+ of them business leaders.", ["R5"])
DEMO_USE = (f"No response times or visitor numbers are published for the public demo. Its test result is 47 of 60 tries (78%) on invented data, {WHERE}.", _DEMO)
WORK_LOOK = (f"The work system, its data and its tests are not public. What you can open is the Analyst Agent demo, which shows the SQL behind each answer. Its own test result, 47 of 60 tries (78%) on invented data, is {WHERE}.", _DEMO)
BOTH = (f"They are two separate tests, on different data. The public demo was right on 47 of 60 tries (78%) on invented data, and that result is {WHERE}. At work, I cut the AI analyst's error rate from 21% to 4.2% on 1,850 labeled questions; that test is not public.", ["M4", "R6", "M8"])
CLARIFY = ("Do you mean the public demo on this site, or the AI analyst people used at work?", [])
NO_CASE = ("There is no case study or write-up on that here. My delivered work is in retail, hospitality and telecom, on Google Cloud and BigQuery. What you can inspect is the demos on this site, which run on invented data.", ["N1", "T14", "T10", "M8"])
NOTHING = ("There is nothing to open here for that. What you can inspect is the demos on this site, which run on invented data, and the Work page, which says what I built and how the demos were tested.", ["T10", "M8"])
BREAKDOWN = ("No audit or line-by-line breakdown of that business value is published here. About $1.8M of the $8.8M is measured: tracked online sales, an outside vendor's contract that ended, and recovered hotel bookings. About $7M is modeled, from decisions teams made with my forecasts and AI analyst.", ["R1", "R2"])
# project -> its words, what its demo page shows, and the result from work that goes beside it
OTHER = {
    "next-purchase": (r"next[- ]purchase|repeat (?:buyers?|customers?)", ("The **Next Purchase** demo shows its test: 41.5% of returning members bought something suggested, against 37.6% for a bestseller list. That is on invented data.", ["M3", "M8"]),
                      ("At work, these recommendations had to pass a backtest before each release, and I haven't shared its score.", ["P5"])),
    "also-bought": (r"also[- ]bought|recommend\w*|bundles?|a/b", ("The **Also Bought** demo shows its test: the model finds a later purchase 16.5% of the time and a plain bestseller list gets 17.1%. That is on invented data.", ["M10", "M8"]),
                    ("At work, my recommendation engine delivered 5% more units per order than the outside vendor's, in a 50/50 website A/B test across selected categories.", ["R7"])),
    "forecast": (r"demand|(?<!fulfillment )(?<!shipment )forecast\w*|error tables?", ("The **Demand Forecast** demo has an error table under \u201cHow good is it?\u201d, with each model beside a seasonal baseline. It runs on invented data and compares models, not single products.", ["M1", "M8"]),
                 ("At work, my demand forecasts reached 93% median weekly accuracy across 10+ product categories.", ["R9"])),
}
RESULTS = {"R5", "R6", "M4"}   # the facts that hold a result of the analyst, at work or in the demo
NOT_PUBLIC = "The tables and tests from work are not public."
DEMO_SAID, WORK_SAID = re.compile(r"47 (?:of|out of) 60|78 ?%"), re.compile(r"1,850|4\.2 ?%|21 ?%|\b72\+")
# A remark that the evidence is not shared would contradict the evidence beside it. "I haven't shared which kinds of errors" would not.
DENIED = re.compile(r"\b(?:eval\w*|qa|test\w*|accura\w*|scor\w*|benchmark\w*|error rate|results?|repo\w*|reports?|link|case stud\w+|tables?)\b", re.I)
# What a sentence says when it is about the evidence, which the approved text already covers.
ABOUT_IT = re.compile(r"\$(?:1\.8|7|8\.8) ?M\b|47 (?:of|out of) 60|78 ?%|1,?850|4\.2 ?%|21 ?%|\b72\+|\b(?:12 seconds|2 to 3 days|demos?|work page|invented data|synthetic|error rate|labell?ed questions|public(?:ly)?)\b", re.I)

# ---- the words for each system ----
_ONE = r"(?:version|analyst|bot|tool|one|system|assistant|agent|evaluation|test|score|result|benchmark|app)"
DEMO = re.compile(rf"\bdemos?\b|\bsandbox\b|\b(?:public|published|sample|online|website(?! a/b)|portfolio|synthetic|invented|fake|toy|mock)(?:[- ]data)? (?:\w+ ){{0,2}}?{_ONE}s?\b|78 ?%|\b47 (?:of|out of|/) ?60\b|47/60", re.I)
WORKPLACE = re.compile(rf"\b(?:production|prod|workplace|day[- ]job|at work|for work|on the job|at (?:his|your|the) (?:job|company|employer))\b|\b(?:work|real|live|actual|internal|in-?house|company) (?:\w+ )?(?:{_ONE}|users?|people|deployment|business|data|questions?)s?\b|\bpeople (?:\w+ )?used\b|\b(?:staff|leaders|colleagues|employees|teams) (?:\w+ )?used\b|\b(?:your|the) employer\b|1,?850|\b4\.2\b|\b21 ?%", re.I)
_EXCEPT = r"\b(?:ignor(?:e|ing)|forget(?:ting)?(?: about)?|leav(?:e|ing) (?:out|aside)|(?:set|put)(?:ting)? aside|apart from|aside from|other than|besides|except(?: for)?|rather than|instead of|excluding|never ?mind|skip(?:ping)?|not(?: about| on| in| from)?|(?:don['\u2019]?t|do not) mean) (?:[\w'\u2019-]+ ){0,2}?"
LOOK = re.compile(r"\b(?:inspect|look(?:ing)?(?: at| into| for)?|see|open|examine|check|verify|confirm|reproduce|rerun|replicate|explore|review|audit|read|find|browse|show me|point me|where|link|click)\b", re.I)
TESTED = re.compile(r"\b(?:eval(?:s|uat\w*)?|qa|accura\w*|test(?:s|ed|ing)?|measur\w*|scor\w*|benchmark\w*|error(?:s| rates?)?|failure rate|reliab\w*|evidence|proof|prove[sn]?|(?:how (?:good|well|often))|perform(?:ed|ance)?|correct(?:ness)?|(?:gets? |was |is |are )(?:it |things |answers )?right|results?|track record|how did [\w ]{2,30} (?:do|perform|score|fare))\b|4\.2 ?%|78 ?%|47 (?:of|out of) 60|47/60|1,?850|\b21 ?%", re.I)
SPEED = re.compile(r"\b(?:(?:how|that|as|so|this) (?:fast|quick)|quick(?:er|ly)|faster|speed|slow(?:er)?|seconds|latency|(?:response|answer) times?|wait)\b", re.I)
USED = re.compile(r"\b(?:adopt\w*|users?|(?:how many|which|what) (?:people|leaders)|who used|usage|uptake|how fast|response times?)\b", re.I)
PUBLIC = re.compile(r"\b(?:public(?:ly)?|published|(?:this|your|the) (?:site|website|portfolio|page)|(?:on|from) here|here|online|(?:my|our)sel(?:f|ves))\b", re.I)
SHOWS = re.compile(r"\b(?:does|do|did) (?:it|that|this|they|those|the demo) (?:\w+ )?(?:show|include|contain)\b", re.I)
AGAINST = re.compile(r"\b(?:compar\w*|versus|vs\.?|same|difference|differ\w*|equal|equivalent|match\w*|as the|apply|applies|represent\w*|better|worse|higher|lower|stack up|both|between|stand in for)\b", re.I)
RANKED = re.compile(r"\b(?:better|worse|higher|lower|stack up|compare[sd]?)\b", re.I)
SAME = re.compile(r"\b(?:same|equal|equivalent|as the|apply|applies|represent\w*|stand in for|cite|quote|use (?:that|it|this)|(?:the|your) (?:production|real|work|official) (?:number|score|figure|result)s?)\b", re.I)
YES_NO = re.compile(r"^\W*(?:(?:so|and|but|ok|okay|then|wait)\W+)*(?:is|are|was|were|can|could|does|do|did|should|would|may|might)\b", re.I)
IT = re.compile(r"\b(?:that|this|it|its|those|these|them|the (?:number|figure|score|result|test|claim|percentage)s?)\b", re.I)
CAN_I = re.compile(r"\b(?:where|how (?:can|do|would|could) (?:i|we|someone)|can (?:i|we)|could (?:i|we)|is (?:that|this|it|there)|are (?:those|these|they)|you got|any|show me|point me|link)\b", re.I)
CHECK_IT = re.compile(r"\b(?:check|see|verify|confirm|find|look|inspect|reproduce|rerun|replicate|written|published?|public(?:ly)?|documented|evidence|proof|source|link|shown|audit)\b", re.I)
SHOW_ME = re.compile(r"\b(?:where|how) (?:can|could|would|do|should|might) (?:i|we)\b|\b(?:can|could|may) (?:i|we)\b|\b(?:show|point) (?:me|us)\b", re.I)
RERUN = re.compile(r"\b(?:reproduc\w*|re-?run\w*|replicat\w*|repeat(?:ed|ing)? (?:that|the|this|it))\b", re.I)
REPORT = re.compile(r"\b(?:repo(?:sitory)?|git" r"hub|(?:test|full|evaluation) report|white ?paper|write-?up)\b", re.I)
CASE = re.compile(r"\b(?:case stud(?:y|ies)|write-?ups?|articles?|blog(?: posts?)?|white ?papers?)\b", re.I)
THEIRS = re.compile(r"\b(?:our|my) (?:own )?(?:[\w-]+ ){0,2}(?:forecast\w*|models?|data|analyst|system|dashboards?|numbers?|results?|accuracy|reports?|site|website|product)\b|\byou (?:test|check|review|audit|evaluate) (?:our|my)\b", re.I)
HOW_I = re.compile(r"^\W*(?:how|why|what) (?:do|did|would|was|were)(?:n't)? (?:you|it|they|the)\b(?!.*\b(?:public\w*|demos?|sandbox)\b)(?!.*\b(?:errors?|error rate|score|result|accuracy|perform)\b)|\bwhat (?:\w+ly )?(?:caused|drove|made|got|brought)\b|\bwhy\b", re.I)   # how I test, not how it did
ELSE = re.compile(r"\b(?:search|fulfil+ment|shipments?|simulator|discount|(?<!test )(?<!evaluation )reports?|persona|hotels?|telecom|churn|vendor|revenue|\$?8\.8\w*|\$?7 ?m\b|\$?1\.8\w*)\b", re.I)


def _which(text: str) -> str:
    """The project a question names. The analyst when it names none, and "other" for one whose demo publishes no test."""
    if re.search(r"\b(?:analyst|bot)\b", text, re.I):
        return "analyst"
    if re.search(r"\berror tables?\b", text, re.I):
        return "forecast"
    return next((p for p, (words, *_) in OTHER.items() if re.search(rf"\b(?:{words})", text, re.I)), "other" if ELSE.search(text) else "analyst")


def _kept(question: str) -> tuple[str, set[str]]:
    """The question without what it rules out, and the systems that it rules out."""
    out = set()
    for name, rule in (("demo", DEMO), ("workplace", WORKPLACE)):
        left = re.sub(rf"{_EXCEPT}(?:{rule.pattern})|(?:{rule.pattern}) aside\b", " ", question, flags=re.I)
        if left != question:
            question, _ = left, out.add(name)
    return question, out


def named(question: str) -> set[str]:
    """The systems that the words of this message point to. Ruling one out points to the other."""
    left, out = _kept(question)
    found = {name for name, rule in (("demo", DEMO), ("workplace", WORKPLACE)) if rule.search(left)}
    return found or ({"demo", "workplace"} - out if len(out) == 1 else set())


def _pair(question: str) -> tuple[str, list[str]]:
    text, ids = BOTH
    if YES_NO.search(question) and SAME.search(question) and not RANKED.search(question):
        return "No, they" + text.removeprefix("They"), ids
    return (f"The demo scored lower, and they{text.removeprefix('They')}" if RANKED.search(question) else text), ids


def reply(system: str, project: str, wants: str, question: str = "") -> tuple[str, list[str], str] | None:
    """The approved evidence: text, facts and project. None when the usual answer should say it."""
    if project == "analyst":
        ready = {"unclear": WORK_LOOK if wants == "look" else CLARIFY, "both": _pair(question), "workplace": WORK_LOOK if wants == "look" else WORK_SPEED if SPEED.search(question) else WORK_USE if wants == "use" or USED.search(question) else WORK_SCORE,
                 "demo": DEMO_RERUN if RERUN.search(question) else DEMO_REPORT if REPORT.search(question) else DEMO_LOOK if wants == "look" else DEMO_USE if wants == "use" or SPEED.search(question) else DEMO_SCORE}.get(system)
        return (*ready, project) if ready else None
    if wants == "look" and re.search(r"\berror tables?\b", question, re.I):
        project = "forecast"   # the one demo that shows such a table
    if project == "other":   # the model names a project only when it is sure
        project = _which(question) if re.search(rf"\b(?:{'|'.join(words for words, *_ in OTHER.values())})", question, re.I) else "other"
    if project in OTHER:
        _, (demo, on_demo), (work, at_work) = OTHER[project]
        if system == "both":
            no = YES_NO.search(question) and not RANKED.search(question) and wants != "look"   # "did that come from the demo?"
            return f"No. {work} {demo}" if no else f"{demo} {work}", [*at_work, *on_demo] if no else [*on_demo, *at_work], project
        if system == "workplace" and wants == "look":
            return f"{NOT_PUBLIC} {demo}", on_demo, project
        return (demo, on_demo, project) if system == "demo" and (wants == "look" or TESTED.search(question) or AGAINST.search(question) or re.search(r"\bbeats?\b|\bgood\b", question, re.I)) else None   # what a demo's money figure means is not its test
    if wants != "look":
        return None
    return (*(BREAKDOWN if project == "value" else NO_CASE if CASE.search(question) else NOTHING if system != "demo" else DEMO_LOOK), "analyst" if project == "other" and system == "demo" else project)


def at_work(project: str) -> tuple[str, list[str], str] | None:
    return (*OTHER[project][2], project) if project in OTHER else None


def meant(said: object, question: str, history: list[dict] | None = None) -> tuple[str, list[str], str] | None:
    """The evidence for what the model says they ask about. When the plain words of the message say otherwise, they get both, each with its label.
    "It", right after an answer about both, could be either, whatever the model makes of it."""
    if not isinstance(said, dict) or said.get("system") not in SYSTEMS[1:] or said.get("project") not in PROJECTS or said.get("wants") not in WANTS or THEIRS.search(question):
        return None
    system, words = said["system"], named(question)
    if words and system != "both" and said["project"] in ("analyst", *OTHER) and system not in words:
        system = "both" if system != "unclear" or len(words) == 2 else next(iter(words))
    before = (history or [{}])[-1].get("answer", "")
    if said["project"] in OTHER and said["wants"] != "look" and not re.search(r"\b(?:demos?|sandbox|sample|site|bestsellers?)\b", f"{question} {before}", re.I):
        return None   # two of my projects side by side, with no demo in sight
    if not words and said["project"] == "analyst" and not AGAINST.search(question) and not re.search(r"\b(?:they|them|those|these|two|each)\b", question, re.I) and IT.search(question) and DEMO_SAID.search(before) and WORK_SAID.search(before) and not re.search(r"\b(?:here|site|website|page|public\w*|published|online)\b", question, re.I):
        system = "unclear"
    return reply(system, said["project"], said["wants"], question)


def read(question: str, history: list[dict] | None = None) -> tuple[str, list[str], str] | None:
    """The same evidence when there is no model to ask: which system is meant, from the wording of the message and the last answer."""
    if len(question) > 300 or THEIRS.search(question):
        return None
    if CASE.search(question) and re.search(r"\b(?:public\w*|published|any|have|has|is there|where|see|read)\b", question, re.I):
        return reply("workplace", "other", "look", question)
    if re.search(r"8\.8", question) and re.search(r"\b(?:audit\w*|line[- ](?:items?|by[- ]line)|itemi[sz]ed|ledger|memo)\b", question, re.I):
        return reply("workplace", "value", "look", question)
    last = (history or [{}])[-1]
    before, said = last.get("question", ""), last.get("answer", "")
    words, (text, _) = named(question), _kept(question)
    if said == CLARIFY[0]:   # they say which one, and still want what they asked before
        system = "both" if len(words) == 2 or re.search(r"\b(?:both|each|either)\b", question, re.I) else next(iter(words), "workplace" if re.search(r"\bwork\b", question, re.I) else "demo" if PUBLIC.search(question) else "")
        return reply(system, "analyst", "look" if LOOK.search(before) and CAN_I.search(before) else "score", before) if system else None
    on = {name for name, rule in (("demo", DEMO_SAID), ("workplace", WORK_SAID)) if rule.search(said)}
    project, short, analyst = _which(text), len(question) < 130, re.search(r"\b(?:analyst|bot)\b", text, re.I)
    look = bool(CAN_I.search(text) and CHECK_IT.search(text) or LOOK.search(text) and SHOW_ME.search(text) or RERUN.search(text))
    tested = TESTED.search(text) or USED.search(text) or SPEED.search(text) and (words or analyst)
    if short and on and project == "analyst" and not analyst and not HOW_I.search(text):   # the last answer was about the analyst
        look = bool(CAN_I.search(text) and CHECK_IT.search(text) or RERUN.search(text) or SHOWS.search(text) and words)
        against = AGAINST.search(text) or SAME.search(text)
        if against and len(on | words) == 2:
            return reply("both", project, "score", question)
        switch = words and len(question) < 60 and re.match(r"\W*(?:(?:and|so|but|ok|okay|now|then|back)\W+)*(?:what about|how about|to|at|on|in|for|the)\b", question, re.I)
        if look or switch or tested and (words or IT.search(text)):
            system = "both" if len(words) == 2 else next(iter(words), "") or ("demo" if PUBLIC.search(text) and "demo" in on else next(iter(on)) if len(on) == 1 else "unclear")
            return reply(system, project, "look" if look else "score", question)
        return None
    if said and short and not on and not analyst and project == "analyst" and IT.search(text) and look and "demo" not in words:   # a figure of another project
        if not re.search(r"\d", said) or re.search(r"\b(?:demo|invented data|chats|30 days|haven['\u2019]t shared)\b", said, re.I):
            return None
        other = next((p for p, (known, *_) in OTHER.items() if re.search(rf"\b(?:{known})", f"{before} {said}", re.I)), "value" if re.search(r"8\.8", f"{before} {said}") else "other")
        return reply("workplace", other, "look", question)
    if not tested or HOW_I.search(text):
        return None
    public = PUBLIC.search(text) or "demo" in words
    if project != "analyst":
        if words == {"demo", "workplace"} and AGAINST.search(text):
            return reply("both", project, "score", question)
        seen = public and LOOK.search(text) or re.search(r"\berror tables?\b", text, re.I) and re.search(r"\b(?:publish\w*|public|where|see|open)\b", text, re.I)
        return reply("demo" if "demo" in words or public and project != "forecast" or LOOK.search(text) and public else "workplace", project, "look", question) if seen and project in OTHER else None
    if len(words) == 2:
        return reply("both", project, "score", question)
    if "workplace" in words:
        return reply("workplace", project, "look" if look and not USED.search(text) else "score", question) if look or analyst or USED.search(text) or re.search(r"\berrors?\b", text, re.I) else None
    if "demo" in words or public and LOOK.search(text) or look:
        return reply("demo", project, "look" if look or LOOK.search(text) else "score", question)
    return reply("workplace", project, "score", question) if analyst and not LOOK.search(text) else None


def leaves_out(parts: list[str], history: list[dict] | None = None) -> bool:
    """Whether a message with several requests has one that the evidence does not answer."""
    return any(not read(p, history) and not any(rule.search(p) for rule in (TESTED, USED, SPEED, LOOK, AGAINST)) for p in parts)


def misplaced(question: str, text: str) -> str | None:
    """A live answer with one system's figures for someone who asks only about the other."""
    words = named(question)
    if words == {"demo"} and WORK_SAID.search(text) and not DEMO_SAID.search(text):
        return "they ask about the public demo; give its own result, 47 of 60 tries on invented data, or leave out the figures from work"
    if words == {"workplace"} and DEMO_SAID.search(text) and not WORK_SAID.search(text):
        return "they ask about the system used at work; leave out the demo's figures"
    return None


def links(text: str, usual: list[dict]) -> list[dict]:
    return [WORK_PAGE, *usual] if WHERE in text else usual
