"""Checks that run on every live answer before a visitor sees it. A problem is returned as a sentence the model can act on."""
from __future__ import annotations

import re

LINKS = {   # project -> (label, page, what a visitor can inspect there)
    "analyst": ("Analyst Agent", "/analyst/", "Ask why a number moved and inspect the SQL. Sample data."),
    "forecast": ("Demand Forecast", "/demand-forecast/", "Inspect 120 days of forecast sales and the stock at risk. Sample data."),
    "simulator": ("Discount Simulator", "/demand-forecast/#discount", "Try a discount and see what it does to sales and margin. Sample data."),
    "fulfillment": ("Fulfillment Forecast", "/fulfillment-forecast/", "Inspect planned online shipments by store. Sample data."),
    "also-bought": ("Also Bought", "/also-bought/", "Inspect what is suggested beside a product, and why. Sample data."),
    "next-purchase": ("Next Purchase", "/next-purchase/", "See which customers are due and what to offer them. Sample data."),
    "search": ("Category and Search", "/category-search/", "Type a search and see which page it reaches. Sample data."),
    "reports": ("Retail Reports", "/analytics/", "Inspect products that sell in stores but are missing online. Sample data.")}
MAX_CHARS = 1400
SCALE = {"k": 1e3, "m": 1e6, "b": 1e9, "million": 1e6, "thousand": 1e3, "billion": 1e9}
NUMBER = re.compile(r"(?<![\w/.])[$₹]?(\d[\d,]*(?:\.\d+)?)\s?(%|percent\b|million\b|thousand\b|billion\b|[KMB]\b)?", re.I)
WORDS = "two three four five six seven eight nine ten eleven twelve fifteen twenty thirty fifty hundred hundreds dozen dozens decade decades".split()
COUNTED = re.compile(rf"\b({'|'.join(WORDS)})\b(?=(?:\W+\w+)?\W+(?:years?|months?|clients?|customers?|people|engineers?|scientists?|teams?|companies|industries|projects?|models?|stores?))|\b(decades?)\b", re.I)
# A tool or industry I have no delivered work in may only appear in a sentence about how I would deliver there.
WOULD = re.compile(r"\b(?:would|could|can|will|carr(?:y|ies)|appl(?:y|ies)|bring|transfers?|translates?|adapt|extends?|on any|interchangeable)\b|\bI['’]d\b", re.I)
NOT_ON = re.compile(r"\bnot (?:on |in |with )?(?:(?:snowflake|databricks|aws|azure|sap)(?:,? (?:or|and|nor) |, )?)+", re.I)   # the ones I have confirmed
CLAIM = re.compile(r"\bI(?:['’]ve| have| had)?(?: also| already| successfully)? (?:use[ds]?|built|work(?:ed)?|r[au]n|shipped|deployed|delivered|led|know|managed|developed|implemented)\b([^.;\n]*)|\b(?:my|have|of) (?:\w+ )?experience (?:with|in|on)\b([^.;\n]*)|\bmy [^.;,\n]{0,40}?\b(?:ran|runs?|used?|uses|built|deployed|live[sd]?) (?:on|in|with|for)\b([^.;\n]*)", re.I)
TURN = re.compile(r"\b(?:would|could|can|will|carr(?:y|ies)|transfers?|translates?|extends?|appl(?:y|ies))\b|['’]d\b", re.I)
NEGATIVE = re.compile(r"\bI (?:have not|haven['’]t|have never|have no\b|do not have|don['’]t have|do not claim|don['’]t claim|did not|didn['’]t|lack|cannot|can['’]t|am not|have only|only have)|\bI['’](?:ve (?:not|never|only)|m not)\b|\b(?:no|without|limited|lack of) (?:\w+ ){0,3}experience\b|\bnot (?:in|part of) (?:the|my) work\b|\bnothing to show\b|\bnot done\b", re.I)
# Things I have not worked with, or that the facts do not mention. They may only appear in a sentence that says so.
UNPROVEN = re.compile(r"\b(aws|amazon web services|azure|sap|s/4hana|abap|snowflake|databricks|spark|pyspark|hadoop|kafka|flink|beam|fivetran|airbyte|nifi|teradata|informatica|synapse|redshift|sagemaker|kubernetes|docker|terraform|"
                      r"pytorch|keras|langchain|langgraph|llamaindex|openai|gpt[\w.-]*|chatgpt|mistral|power ?bi|qlik|dbt|oracle|salesforce|hubspot|k8s|openshift|computer vision|robotics|speech recognition|"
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
# Finished work told as if it still runs. Habits ("I keep", "I ship") and the persona the team still uses are in the present on purpose.
STILL = re.compile(r"\b(?:I|we) (?:currently |now )?(?:run|publish|refresh|retrain|schedule|serve)\b|\b(?:forecasts?|engine|recommendations?|rankings?|analyst|it|they|feeds?|system) (?:now |currently )?(?:runs?|(?:is|are) (?:used|refreshed|published|run))\b", re.I)
NOT_PAST = re.compile(r"\b(?:would|could|can|will|demos?|if|when|site|chat|persona)\b", re.I)
GAP = re.compile(r"\b(?:I (?:have not|haven['\u2019]t) (?:shared|published|said)|(?:that|this)(?: detail| part)? (?:is not|isn['\u2019]t) something I (?:have shared|share)(?: here)?)\b(?:(?! (?:but|though|so|because|since)\b| and (?:I|my|the|it|we|our|they)\b)(?:[^.,;:!?\n]|[.,](?=\d))){0,90}[.,;]?", re.I)

# ---- what I did, owned and why: claims with no number or name to check, so they are compared with the cited facts ----
_Q = "['\u2019]"
_WHO = rf"\b(?:I|we|my team|our team|the team)(?:{_Q}ve)?(?: \w+){{0,2}}"
PICKED = rf"{_WHO} (?:chose|picked|selected|preferred|switched|decided|went|opted|used|kept|adopted|dropped|replaced)\b"   # taking one thing over another
CHOSE = rf"(?:{PICKED}|{_WHO} (?:moved|built|shipped|changed|made)\b)"
ALONE = re.compile(r"\b(?:single[- ]?handed(?:ly)?|by myself|on my own|all by me|solely|solo|(?:the )?sole \w+|I (?:alone|personally)|(?:was|am) the only|every (?:single )?line|(?:all|most) (?:of )?the code|from scratch|end[- ]to[- ]end|without (?:a|any|my) (?:team|help))\b|\bI \w+(?: [\w,-]+){0,9} myself\b|\b(?:writing|building|coding|designing|doing)\b[^.]*\bmyself\b"
                   r"|\bI \w+(?: \w+){0,3} entirely\b|\bI (?:built|wrote|did|made|designed|created|developed|coded)\b[^.,]{0,12}?\b(?:the (?:whole|full|complete)|all of|all the|everything)\b", re.I)
END_TO_END = re.compile(r"\bend[- ]to[- ]end\b", re.I)
OWNED = re.compile(rf"(?:\bI|{_Q}ve|\b(?:have|and|also|then)) (?:(?:fully|solely|personally|also) )?owned\b|\bI took (?:full )?ownership\b|(?:\bI|\band) was (?:\w+ly )?(?:responsible|accountable|in charge)\b|\bI was the (?:\w+ )?owner\b|\bI had (?:full |sole |complete )?(?:ownership|responsibility)\b", re.I)
_CREW = r"(?:(?:my|the|our) )?(?:team|engineers|data scientists|data engineers)"
_TOOK = r"(?:\w+ ){0,2}?(?:handled|led|built|wrote|did|focused|took|ran|worked|covered|designed|coded|implemented|maintained|managed|created|developed|owned)"
SPLIT = re.compile(rf"\b{_CREW} {_TOOK}\b.*(?:\b(?:and|while|but|whereas)|;) I {_TOOK}\b|\bI {_TOOK}\b.*(?:\b(?:and|while|but|whereas)|;) {_CREW} {_TOOK}\b", re.I)
HABIT = re.compile(r"(?<!not )(?<!n't )(?<!n\u2019t )\b(?:always|every (?:morning|sprint|client|customer|project|team|release)|each (?:sprint|client|project|release))\b", re.I)
OFTEN = re.compile(r"\b(?:daily|nightly|hourly|weekly|biweekly|monthly|quarterly|annual(?:ly)?|yearly|(?:every|each) (?:(?:two|three|few|other) )?(?:hour|day|week|month|quarter|year)s?)\b", re.I)
REASON = re.compile(rf"({CHOSE}.*?)\b(?:because|due to|thanks to|so that|so (?!I\b|far\b|much\b|many\b)|the reason|for (?:its|their)|as (?:it|they) (?:was|were|is|are|had|gave)|since (?!\d))(.*)|({_WHO} (?:chose|picked|selected)\b[^:]*):(.*)", re.I)
REASON_FIRST = re.compile(rf"^(?:because |since (?!\d))?(.*?),? so ({CHOSE}.*)|^(?:because|since(?! \d))\s+(.*?),\s*({CHOSE}.*)", re.I)
REASON_TO = re.compile(rf"({_WHO} (?:chose|picked|selected|opted|went with)\b.*?)\bto (?!(?:two|a|the|an)\b)(\w+ .*)|({PICKED}.*?)\b(?:for|to)\s+((?:\w+ ){{0,4}}?(?:fast|quick|speed|cheap|low|latency|cost|scal|reliab|eas[iy]|simpl|secur|performan).*)", re.I)   # "to keep latency low"
PASSIVE = re.compile(r"(.*\b(?:was|were) (?:chosen|picked|selected)) (?:to|for|because|since|as|due to)\b(.*)|(.*\b(?:was|were) used) (?:because|since|due to)\b(.*)", re.I)
FOR_WHAT = re.compile(rf"({_WHO} (?:chose|picked|selected|went with)\b[^,]*?)\bfor ((?!(?:[\w-]+ ){{0,3}}?(?:analyst|persona|chatbot|assistant|agent|recommend\w*|forecast\w*|search|report\w*|pipelines?|projects?|work|team|divisions?|categor\w+|stores?|clients?)\b).+)", re.I)   # "chose Gemini for multi-turn conversation" is a reason, "for the analyst" is not
PRAISE = re.compile(r"^(?:it|they|that|this)\b.{0,20}\b(?:was|were|had|gave|offered|cost)\b.*\b(?:cheap|fast|quick|accura|best|better|simpl|eas[iy]|reliab|scal|strong|lower|less|fewer)", re.I)   # "I chose X. It was the cheapest."
_MOVED = r"\b(?:cut|reduced|lowered|improved|raised|increased|brought|reached|got|fell|dropped|rose|went|achieved|delivered)\b"
CAUSE = re.compile(rf"{_MOVED}.*?\d.*?\b(?:through|thanks to|because of|due to|because|using(?! (?:them|it)\b)|via|once|by (?=\w+ing\b)|(?:after|when) (?=(?:I|we|my team|the team)\b)|with (?!(?:a|an|under|over|about|teams?|\w+ teams|planners|leaders|merchants)\b|[^.]*\b(?:relying|using|acting)\b|\d))\s*((?!\d).*)"
                   rf"|^(?:by|through|thanks to|because of|due to)\s+((?!\d).*?),.*{_MOVED}.*\d"
                   rf"|{_MOVED}[^.]*?\bby\s+(\w+ing\b[^,]*),.*\d"
                   r"|\b(?:achieved|did|reached|got|managed) (?:this|that|it) (?:through|by|with|using|via|thanks to)\s+(.*)", re.I)
TOOL = re.compile(r"\b(?:bigquery|gemini|vertex ai|google cloud|fastapi|airflow|dataform|looker|tableau|copilot|xgboost|lightgbm|prophet|python|claude|llama|hive|presto|cassandra|svd|tensorflow|two-tower|association rules)\b", re.I)
# Two kinds of claim that no approved fact makes, however they are worded: who joined or was trained, and what was hard or broken.
_THING = r"(?:models?|networks?|forecasts?|engines?|pipelines?|reports?|dashboards?|tools?|systems?|simulators?|personas?|recommend\w*|analysts?|chatbots?|assistants?|solutions?|products?|apps?|led|mentored|the|an?|my|our|churn|for|that|which|with|by|so|used|on|in)"
_GROUP = r"(?:team(?!['\u2019]s)|teams(?!['\u2019])|engineers?|scientists?|staff|people|planners?|leaders|marketers|merchants|users|hires)\b"
_SOME = rf"(?:(?:the|an?|my|our|this|that|all|all of|most of|every|each) ){{0,2}}(?:(?!{_THING}\b)[\w-]+ ){{0,6}}?"
STAFFED = re.compile(rf"\b(?:I|we|and)(?:{_Q}ve)? (?:\w+ )?(?:hired|recruited|onboarded|interviewed|upskilled)\b|\b(?:hired|recruited|onboarded|upskilled|trained|taught|staffed|assembled|put together|brought (?:in|on|together)|built(?: up)?|created|formed|grew|scaled|expanded) {_SOME}{_GROUP}|\b(?:trained|taught) {_SOME}(?:analysts|them)\b"
                     rf"|\b{_GROUP}[^,;]{{0,30}}\b(?:was|were|I|I had|I personally) (?:\w+ )?(?:hired|recruited|trained|onboarded|upskilled)\b|\btrained and mentored\b|\bmentored and trained\b|\bI did (?:all )?(?:of )?the (?:hiring|recruiting|training)\b"
                     rf"|\b(?:I|we)\b[^.;\n]*\b(?:hire|recruit|onboard|recruiting|recruitment|onboarding|hiring(?! (?:team|manager)))\b|\b(?:helped|I|we) (?:to )?(?:\w+ and )?train {_SOME}{_GROUP}|\b(?:trained|taught) (?!(?:an?|the|my|our) AI ){_SOME}(?:stakeholders?|managers?|executives?|developers?|analysts?)\b", re.I)
_TROUBLE = r"(?:problem|challenge|obstacle|issue|hurdle|difficulty|difficulties|bottleneck|struggle|barrier|headache|pain point|resistance|pushback)s?"
TROUBLE = re.compile(rf"\b(?:biggest|main|hardest|toughest|worst|greatest|major|key|primary|constant)(?: \w+){{0,2}} (?:{_TROUBLE}|part)\b|\b(?:one|a|an|the|our|my|first|real)(?: \w+){{0,2}} {_TROUBLE}(?: \w+){{0,4}} (?:was|were|came)\b|\b(?:was|were|proved|became) (?:\w+ ){{0,3}}{_TROUBLE}\b|\b(?:faced|hit|met|had|overcame|ran into) (?:\w+ ){{0,3}}{_TROUBLE}\b"
                     r"|\b(?:struggled|wrestled|battled|fought) with\b|\b(?:suffered from|plagued by|held (?:us |me )?back|slowed (?:us|me) down)\b|\bwhat made (?:it|this|that) (?:hard|difficult)\b"
                     r"|\b(?:poor|bad|messy|dirty|incomplete|inconsistent|unreliable|low)[- ](?:\w+[- ]){0,2}(?:data|records|counts)\b|\b(?:data|records)(?: \w+){0,4} (?:was|were) (?:\w+ )?(?:poor|bad|messy|dirty|incomplete|inconsistent|unreliable|wrong)\b", re.I)
# Nothing says who designed what, so the design itself can be described but not claimed.
DESIGNED = re.compile(rf"\b(?:I|and)(?:{_Q}ve| have| had)? (?:\w+ )?(?:designed|architected|conceived|devised|invented|masterminded|structured|came up with)\b|\b(?:designed|architected|conceived|devised|invented) by me\b|\bI was the (?:\w+ ){{0,2}}(?:architect|designer|mastermind)\b"
                      rf"|\b(?:design|architecture|idea|concept)s? (?:was|were) (?:\w+ )?(?:mine|my own)\b|\bmy (?:own )?(?:idea|design|architecture) (?:was|had|put|let|meant|kept|for)\b|\bI (?:made|took|drove) (?:all |most |every |many )?(?:of )?(?:the )?(?:\w+ )?(?:design|architecture|architectural|technical) (?:decisions?|choices?|calls?)\b", re.I)
# Events in an organization: money, approval and praise. Each needs a fact that reports it, whoever the sentence is about.
EVENT = re.compile(r"\b(?:(fund)(?:ed|ing)|(approv)(?:ed|al|als)|(sign)ed[- ]off|(sign)[- ]off|(green)[- ]?(?:lit|light\w*)|(sponsor)(?:ed|ship)|(invest)ed|(convinc)ed|(persuad)ed|(won) (?:over|support|backing|buy-in|approval)|(buy[- ]in)|(mandat)ed|(applaud)ed|(prais)ed|(award)ed|(promot)ed (?:me|to)|(budget) (?:was|for|increase\w*)|(secured|earned|gained|got) (?:\w+ ){0,3}(?:support|backing|budget|trust))\b", re.I)
_ORG = r"(?:leadership|executives?|management|directors?|board|ceo|cfo|cto|cio|vps?|c-level|company|business|clients?|stakeholders?|sponsors?|finance|leaders?|departments?|divisions?|retailer|merchants|planners|merchandisers|teams?|managers?)"
# What my past work ran on or used, said without "I": "that work ran on full inventory data".
WORK_USED = re.compile(r"\b(?:that|this|the|those|these|my|our|mine) ?(?:\w+ ){0,2}?(?:work|models?|forecasts?|system|project|engine|analyst|pipelines?|one)? (?:ran on|ran with|relied on|drew on|depended on|was (?:built|trained|based) (?:on|with|from)|were (?:built|trained|based) (?:on|with|from)|used|had|needed|required) ([^,;]+)", re.I)
ORG_DID = re.compile(rf"^(?!\W*my leadership\b)(?:\W*(?:and|then|so|but|after|when|once|later)\W+)*(?:(?:the|our|my|their|all|senior|several|many|most|other|\w+ing|\w+) ){{0,2}}{_ORG} (?:\w+ly )?(?:then |also |later |soon )?(?:\w{{3,}}ed|made|gave|chose|took|bought|went|saw|said|told|put|began|won|paid|ran|set|let|got)\b", re.I)
_HELPED = re.compile(r"^(?:in [\w ]+, )?(?!.*\b(?:I|we)\b.*\b(?:cut|reduced|lowered|improved|raised|increased|brought|drove)\b)(.*?)\b(?:cut|reduced|lowered|improved|raised|increased|brought|drove)\b.*\d", re.I)   # "Better prompts cut the error rate to 4.2%"
COMMON = set("about after also answer another because been before being both code could does done each from have help here into just like made make many more most much need never only other over some such than that their them then there these they thing this those through time very want well were what when where which while will with work would your result results team teams model models data project projects mine used using built build".split())
# Different words for the same thing, so that a true statement survives being put another way.
ALIKE = {w: group.split()[0] for group in ("arithmetic math maths sums calculation calculations calculate figures numbers compute computes computed computing", "beat beats beating outperformed outperforms performed win wins won winning better best",
                                           "cheap cheaper cheapest cost costs costly expensive", "fast faster fastest quick quicker quickly speed", "similar alike same close", "save saves saved saving savings", "single simple simpler simplest",
                                           "drop dropped scrapped discarded", "production") for w in group.split()}


def _content(text: str) -> set[str]:
    return {ALIKE.get(w) or w[:5] for w in re.findall(r"[a-z]{3,}", text.lower()) if w in ALIKE or (len(w) > 3 and w not in COMMON)}


def _shared(said: str, source: str) -> float:
    """How much of what a clause says is in the source, from 0 to 1."""
    words = _content(said)
    return len(words & _content(source)) / len(words) if words else 1.0


def also_cited(text: str, cited: list[dict], everything: list[dict]) -> list[dict]:
    """Approved facts that a sentence plainly restates but the model forgot to cite. The answer then shows its source, and is checked against it."""
    out = list(cited)
    for s in sentences(GAP.sub(" ", text)):
        said = {"L1": r"\bI led data science and data engineering teams\b", "L2": r"\bI did the work\b"}
        out += [f for f in everything if f["id"] in said and re.search(said[f["id"]], s)]
        for part in [_claimed(s), *_clauses(_claimed(s))]:
            if len(_content(part)) < 3 or not re.search(r"\b(?:I|my)\b", part, re.I) or max((_shared(part, f["text"]) for f in out), default=0) >= 0.6:
                continue
            projects = {f["project"] for f in out if f.get("project")}   # a source from another project would be the wrong one
            best = max((f for f in everything if f["kind"] == "real" and (not projects or f.get("project", "") in projects | {""})), key=lambda f: (_shared(part, f["text"]), -len(f["text"])))
            if _shared(part, best["text"]) >= 0.6 and len(_content(part) & _content(best["text"])) >= 3:
                out.append(best)
    return list({f["id"]: f for f in out}.values())


def _claimed(s: str) -> str:
    """The part of a sentence that says what was done. What follows "if" or "I would" is advice, not a claim."""
    s = re.sub(rf"\bI{_Q}d (?=(?:\w+ )?(?:built|written|led|chosen|picked|used|owned|done|made|designed|developed)\b)", "I had ", s, flags=re.I)
    s = re.sub(r"(?<=\w) so (?:that )?((?!I\b)[\w' -]{2,40}?) (?:could|can|would)\b", r" so that \1", s, flags=re.I)   # a purpose, not advice
    s = re.sub(r"^\W*if\b[^,]*,?", "", s, flags=re.I)
    past, *rest = TURN.split(s, maxsplit=1)
    past = re.sub(r"[,\s]*(?:\b(?:and|but|so)\s+)?\b(?:I|my(?: [\w-]+){1,3})\s*$", "", past)
    again = re.search(r"[,;]\s*(?:and |but )?(I (?:\w+ )?(?:\w{2,}ed|built|led|wrote|made|ran|chose|did)\b.*)", rest[0], re.I) if rest else None
    return f"{past}, {again[1]}" if again else past


def _why(past: str, before: str) -> tuple[str, str] | None:
    """A choice and the reason given for it."""
    for rule in (REASON, REASON_FIRST, REASON_TO, PASSIVE, FOR_WHAT):
        if m := rule.search(past):
            a, b = [g for g in m.groups() if g is not None][:2]
            return (b, a) if rule is REASON_FIRST else (a, b)
    return (before, past) if before and PRAISE.search(past) else None


def _reason_holds(choice: str, reason: str, cited: list[dict]) -> bool:
    """A reason needs a cited fact that gives it for that very thing. A fact that only names the tool is not a reason."""
    choice = re.split(r"\b(?:and|but) (?=(?:kept|shipped|dropped|changed|chose|picked)\b)", choice, flags=re.I)[-1]   # the reason belongs to the last thing done
    tools = {t.lower() for t in TOOL.findall(choice)}
    if any(f.get("why") and tools <= {t.lower() for t in TOOL.findall(f["text"])} and _shared(reason, f["text"]) >= 0.5 for f in cited):
        return True
    return not re.search(PICKED, choice, re.I) and not re.search(r"\b(?:chosen|picked|selected|were used|was used)\b", choice, re.I) and any(_shared(reason, f["text"]) >= 0.5 for f in cited)   # what something I built was for


def _clauses(s: str) -> list[str]:
    return re.split(r",\s*(?:and\s+)?|;\s*|\s+and\s+(?=(?:I|my|used|ran|was|were|held)\b)", s)


def unbacked(text: str, cited: list[dict]) -> str | None:
    """A claim about what I did, how or why that the cited facts do not carry. It compares words, so it catches the plain
    cases and not every one: see the known limits in web/tests/test_ask_me.py."""
    source = "\n".join(f["text"] for f in cited)
    if any(re.search(r"\bwhy\b.*\b(?:for (?:its|their)|because|due to)\b", m[0], re.I) for m in GAP.finditer(text)):
        return "say only that the reason is not shared, without hinting at one"
    parts = sentences(GAP.sub(" ", text))
    if any(f["kind"] == "real" for f in cited) and not any(f["id"] == "T10" for f in cited) and any(STILL.search(s) and not NOT_PAST.search(s) for s in parts):
        return "that work is finished; describe it in the past tense, such as 'it ran weekly' or 'it was used for'"
    if any(SPLIT.search(x) for x in [*parts, *(f"{a.rstrip('.')} and {b}" for a, b in zip(parts, parts[1:], strict=False))]):
        return "do not split the work into my part and the team's part; say that I led the teams and did the work"
    before, last = "", ""
    for s in parts:
        past = _claimed(s)
        if re.search(rf"\bI(?:{_Q}ve)? le(?:a)?d\b", past) and "to a working product" in source:
            past = END_TO_END.sub(" ", past)   # the approved description of how I lead, not a claim to have done it all
        if (m := ALONE.search(past)) and m[0].lower() not in source.lower():
            return f'"{m[0]}" is not in the facts; say that I led data science and data engineering teams and did the work, then one practice or result from the facts'
        if DESIGNED.search(past) and not (re.search(r"\bdemos?\b", s, re.I)):
            return "no fact says who designed it or whose idea it was; describe how the system worked, and say that I led data science and data engineering teams and did the work"
        for m in EVENT.finditer(past):
            if next(g for g in m.groups() if g).lower() not in source.lower():
                return f'no fact reports this event ("{m[0]}"); leave it out, or say that I have not shared an example of that'
        if (m := WORK_USED.search(past)) and not re.search(r"\bdemos?\b", s, re.I) and _content(m[1]) and max((_shared(m[1], f["text"]) for f in cited), default=0) < 0.5:
            return f'no cited fact says what that work ran on or used: "{m[0].strip()[:100]}"; leave it out'
        for part in _clauses(past):
            if ORG_DID.search(part) and len(_content(part)) >= 2 and max((_shared(part, f["text"]) for f in cited), default=0) < 0.5:
                return f'no cited fact says that they did this: "{part.strip()[:100]}"; leave it out'
        if OWNED.search(past):
            return "the facts do not say what I owned; say that I led data science and data engineering teams and did the work, then one practice or result from the facts"
        if STAFFED.search(past):
            return "no fact says who was hired, trained or brought in, or that I built a team; say that I led data science and data engineering teams, and that I have led and mentored data scientists and data engineers"
        if (m := TROUBLE.search(re.sub(r"\b(?:your|you)\b[^,]*|^\W*(?:for|with|on|when)\b[^,]*,?\s*$", " ", past, flags=re.I))) and not s.rstrip().endswith("?") and not any(_shared(past, f["text"]) >= 0.6 and m[0].split()[-1][:5].lower() in f["text"].lower() for f in cited):
            return f'no fact describes a problem I ran into ("{m[0]}"); say that I have not shared that, then the closest result or how I work'
        if (why := _why(past, before)) and not _reason_holds(*why, cited):
            return "no cited fact gives that reason for my choice; cite the fact that does, or say that I have not shared why"
        before = past if re.search(rf"{_WHO} (?:chose|picked|selected|preferred|switched|went|opted)\b", past, re.I) else ""
        if (m := CAUSE.search(past)) and _shared(next(g for g in m.groups() if g is not None), "\n".join(f["text"] for f in cited if (numbers(s) or numbers(last)) & numbers(f["text"]))) < 0.5:
            return "no cited fact says what caused this result; state the result, and say that I have not shared what caused it if that was asked"
        if (m := next(filter(None, (_HELPED.search(x) for x in re.split(r",\s*(?:and|but|while)\s+", past))), None)) and len(_content(m[1])) > 1 and _shared(m[1], "\n".join(f["text"] for f in cited if numbers(s) & numbers(f["text"]))) < 0.5:
            return "no cited fact says that this caused the result; state the result, and say that I have not shared what caused it if that was asked"
        last = s
        for part in _clauses(re.sub(r"\byour\b[^,]*,?", " ", past, flags=re.I)):
            for m in OFTEN.finditer(part):
                how = m[0].lower()
                unit = next((u for u in ("dai|day", "night", "hour", "week", "month", "quarter", "annual|year") if re.search(u, how)), how)
                if not any((how in f["text"].lower() or (not re.search("two|three|few|other|bi", how) and re.search(rf"\b(?:{unit})", f["text"], re.I))) and _shared(part.replace(m[0], " "), f["text"]) >= 0.4 for f in cited):
                    return f'no cited fact says "{m[0]}" about this; do not say how often it happens'
        if re.search(r"\b(?:I|my|we|our)\b", past, re.I) and not s.rstrip().endswith("?"):
            if (m := HABIT.search(past)) and m[0].lower() not in source.lower() and not (m[0].lower().endswith(" release") and "A release had to" in source):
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
    if any(UNPROVEN.search(m[0]) or ELSEWHERE.search(DEPARTMENT.sub(" ", m[0])) for m in GAP.finditer(whole)):
        return "do not hint at a tool or industry by saying that it is not shared; say what my work was in"
    allowed, words = {n for f in everything for n in numbers(f["text"])}, {w.lower() for f in everything for w in re.findall(r"[A-Za-z][\w&'-]*", f["text"])}
    for m in GAP.finditer(whole):   # saying that something is not shared must not give it away
        if re.search(r"[$₹]", m[0]) or numbers(m[0]) - allowed or COUNTED.search(m[0]) or _strangers(m[0], words) or EMPLOYED.search(m[0]) or any(re.search(rf"\b{f['id']}\b", m[0]) for f in everything):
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
            if not any(_stems(s) & _stems(f["text"]) or (f["kind"] == "demo" and re.search(r"\bdemo\b", s, re.I)) for f in holders):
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
    if re.search(r"\b(?:r[au]n(?:ning)? (?:\w+ )?weekly|weekly (?:runs?|batch\w*)|backtest|marketing slots)\b", text, re.I) and {"R7", "T2", "P4"} & {f["id"] for f in cited} and not re.search(r"customer-level|next[- ]purchase", text, re.I):
        return "the weekly runs and the backtest belong to the customer-level next-purchase system, not to the recommendation engine that replaced the vendor; leave them out or name that system"
    if any(re.search(r"\bweekly\b|\bbacktest", s, re.I) and re.search(r"recommendation engine|\bvendor\b", s, re.I) and not re.search(r"customer-level|next[- ]purchase", s, re.I) for s in sentences(text)):
        return "the weekly runs and the backtest belong to the customer-level next-purchase system, not to the recommendation engine"
    for s in sentences(text):   # two systems: one recommends what goes together, the other what a customer is due for
        if re.search(r"two-tower|\bSVD\b|association[- ]rules", s, re.I) and re.search(r"next[- ]purchase|customer-level", s, re.I) and not re.search(r"separate|different|\bnot\b", s, re.I):
            return "association rules, two-tower networks and SVD belong to the recommendation engine; the customer-level next-purchase system is a different one, so leave it out or describe it in its own sentence"
        if re.search(r"\bvendor\b|\bunits per order\b|\bA/B\b", s, re.I) and re.search(r"next[- ]purchase|customer-level", s, re.I) and not re.search(r"recommendation engine|in-house|separate|different|\bnot\b", s, re.I):
            return "the recommendation engine replaced the vendor and had the A/B test, not the next-purchase system; keep them apart"
    for s in sentences(text):
        if numbers(s) & {"7e+06", "8.8e+06"} and re.search(r"\b(?:revenue(?! planning)|collected|cash|profits?|income|banked)\b", s, re.I) and not re.search(r"\b(?:no|not|none|never|rather than|instead of)\b|n['\u2019]t\b", s, re.I):
            return "the total is measured and modeled value, and the $7M is modeled; never call either of them revenue, cash or profit"
        real, demo = ({n for f in everything if f["kind"] == kind for n in numbers(f["text"])} for kind in ("real", "demo"))
        real, demo = real - demo, demo - real
        if re.search(r"\bdemos?\b", s, re.I) and not numbers(s) & demo and any("%" in n or n == "1850" for n in numbers(s) & real) and not re.search(r"\b(?:production|separate|different|not)\b", s, re.I):
            return "that figure is from production, not from the demo; give the demo's own figure, or put the production result in its own sentence"
    for s in sentences(text):   # the parts of the total belong to several projects, never to one
        if "7e+06" in numbers(s) and bool(re.search("forecast", s, re.I)) != bool(re.search("analyst", s, re.I)):
            return "the $7M comes from the forecasts and the AI analyst together; never credit it to one of them"
        if "8.8e+06" in numbers(s) and re.search("telecom", s, re.I):
            return "nearly all of the $8.8M is from retail; do not spread it across industries"
        if "8.8e+06" in numbers(s) and not re.search(r"1\.8|\b7\s?M|\ball my work|\bacross (?:all|my)\b", s, re.I) and re.search(r"\b(analyst|forecasts?|forecasting|recommendations?|simulator|hotels?|hospitality|telecom)\b", s, re.I):
            return "the $8.8M is the total of all my work; never credit it to one project or industry"
        if re.search("persona", text, re.I) and numbers(s) & {"1850", "21%", "4.2%", "12"} and not re.search(r"analyst(?! agent and)", s, re.I):
            return "the test results and response time belong to the AI analyst, not the marketing persona; name the AI analyst in that sentence"
        amounts = re.split(r"(?=\$\s?\d)", re.sub(r"measured and modeled|\b(?:out )?of (?:the|that|my) \$8\.8\s?M\b", "", s))
        for n, part in enumerate(amounts):   # each amount with what is said about it, up to the clause that leads to the next one
            part = re.split(r";|\b(?:and|while|but|with|plus)\b(?=[^;]*$)" if n + 1 < len(amounts) else r";|\bthe (?:rest|other|remaining|remainder)\b", part)[0]
            if "1.8e+06" in numbers(part) and re.search(r"\bmodeled\b|\bforecast|\banalyst\b", part, re.I):
                return "the $1.8M is the measured part: tracked online sales after identified products went live, an outside vendor's contract that ended, and recovered hotel bookings"
            if "7e+06" in numbers(part) and re.search(r"\bmeasured\b|\bhotel|\bvendor|\btracked\b", part, re.I):
                return "the $7M is the modeled part, from decisions teams made with my forecasts and AI analyst"
        if re.search(r"\bpacking\b", s, re.I) and "packing" in " ".join(f["text"] for f in everything if f["kind"] == "demo") and not re.search(r"\b(?:demo|sample|invented)\b", s, re.I) and not WOULD.search(s):
            return "packing work appears only in the demo; in production I forecast shipments, used for staffing, carrier allocation and peak planning"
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
        away = m[0] if m and (any(ELSEWHERE.search(part) for part in _said(plain)) or not (WOULD.search(s) or re.search(r"\bwhat changes\b", s, re.I) or re.search(r"\byou(?:rs?)?\b", s, re.I))) else None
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
