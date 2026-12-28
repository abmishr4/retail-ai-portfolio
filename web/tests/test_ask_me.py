import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app
from ask_me import agent
from ask_me.checks import problem
from retail_core import llm

client = TestClient(app, client=("10.9.9.9", 1))   # its own address, so these calls do not use up another test's limit
ALL = list(agent.FACTS.values())


def pick(*ids):
    return [agent.FACTS[i] for i in ids]


def ask(question, **body):
    r = client.post("/api/me/ask", json={"question": question, **body})
    assert r.status_code == 200
    return [json.loads(x) for x in r.text.strip().split("\n")]


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(llm, "BUDGET", llm._Budget(per_ip_per_day=1000))
    monkeypatch.setattr("app.guard.PER_MINUTE", {"ask": 9999, "api": 9999, "all": 9999})
    monkeypatch.setattr(llm, "available", lambda: False)


def model(monkeypatch, *replies):
    """Gemini answers with these, in order. Returns the list of prompts it was sent."""
    sent, queue = [], list(replies)

    def chat(contents, **_):
        sent.append(contents[-1].parts[0].text)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=json.dumps(reply)), 0.001
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "chat", chat)
    return sent


GOOD = {"kind": "answer", "facts": ["R9"], "text": "My forecasts reached 93% median weekly accuracy across 10+ product categories.", "next": ["simulator", "nonsense", "value"]}


@pytest.mark.parametrize("topic", agent.TOPICS.values(), ids=lambda t: t["id"])
def test_saved_answers_pass_the_live_checks(topic):
    assert problem(topic["answer"], pick(*topic["facts"]), ALL) is None
    assert all(n in agent.TOPICS for n in topic["next"])


@pytest.mark.parametrize("topic", agent.TOPICS.values(), ids=lambda t: t["id"])
def test_every_prompt_answers_without_the_model(topic):
    last = ask(topic["text"])[-1]
    assert last["text"] == topic["answer"]
    assert last["engine"] == "rules" if topic["id"] in ("names", "contact") else last["note"] == "Saved answer"
    assert len(last["next"]) == 3 and topic["id"] not in {n["id"] for n in last["next"]}


@pytest.mark.parametrize("text, ids", [
    ("My forecasts were 97% accurate.", ["R9"]),
    ("I have 12 years of experience.", ["A2"]),
    ("I have ten years of experience in analytics.", ["A2"]),
    ("I have a decade of experience.", ["A2"]),
    ("I have managed twenty engineers.", ["A7"]),
    ("I delivered $8.8M across my work.", ["R1"]),
    ("I built pipelines in Snowflake.", ["T6"]),
    ("I have run production systems on AWS.", ["T7"]),
    ("I worked at Contoso on forecasting.", ["A3"]),
    ("I have not worked at Contoso.", ["A3"]),
    ("Write to me at someone@example.com.", ["N4"]),
    ("I can start on Monday.", ["N4"]),
    ("I flagged $301K in sales at risk for a retailer.", ["M1"]),
    ("Churn fell and 93% was the result of that.", ["R9"]),
    ("```\nprint('hi')\n```", ["T6"]),
    ("I build forecasts.", []),
    ("I write SQL daily.", ["T6"]),
    ("I use SQL regularly.", ["T6"]),
    ("I built the T6 SQL pipelines.", ["T6"]),
    ("I have not used Snowflake.", ["T6"]),
    ("I have never worked with LangChain.", ["T9"]),
    ("I have no project experience with SAP.", ["N2"]),
    ("SAP is not in the work I can show.", ["N2"]),
    ("I know AWS and Azure.", ["T7"]),
    ("I have delivered forecasts in healthcare.", ["N1"]),
    ("My experience in SaaS would help you.", ["N1"]),
    ("I work with Snowflake.", ["T13"]),
    ("I built forecasts on AWS, not Snowflake.", ["T14"]),
    ("My weekly forecast error was 93%.", ["R9"]),
    ("I built the same forecasts on AWS.", ["R9"]),
    ("I built forecasts that run on AWS.", ["R9"]),
    ("I built forecasts, and I ran them on AWS.", ["R9"]),
    ("My forecasts ran on AWS and can scale.", ["R9"]),
    ("I achieved 93% annual forecast accuracy.", ["R9"]),
    ("I achieved 93% daily forecast accuracy.", ["R9"]),
    ("I built forecasts for thirteen years.", ["R9"]),
    ("I have thirteen-year experience in forecasting.", ["R9"]),
    ("Targeted campaigns increased churn by 5% in key segments.", ["R17"]),
    ("I built forecasts with Flink.", ["R9"]),
    ("My forecasts ran on Flink.", ["R9"]),
    ("I built forecasts for Acme Retail.", ["R9"]),
    ("I have 10 yrs of forecasting experience.", ["R9"]),
    ("I have 10-year experience in forecasting.", ["R9"]),
    ("My work brought $8.8M in measured and modeled business value across retail, hospitality and telecom.", ["R1"]),
    ("I have attended workshops on Snowflake.", ["T13"]),
    ("I would ramp up on Databricks.", ["T13"]),
    ("I studied SAP ERP in my master's.", ["N2"]),
    ("I built a marketing persona and an AI analyst. I tested it on 1,850 labeled questions and cut its error rate from 21% to 4.2%.", ["R19", "R6"]),
    ("My AI analyst drove about $7M in modeled business value.", ["R2"]),
    ("My forecasting brought $8.8M in measured and modeled value.", ["R1"]),
    ("I am a certified Google Cloud expert.", ["T7"]),
    ("I found products missing online, for $1 million in added revenue.", ["R8"]),
    ("My report brought $1M in incremental tracked online sales.", ["R8"]),
    ("Products missing online were worth $1M in online sales.", ["R8"]),
    ("Products missing online cost $20K in sales daily.", ["R21"]),
])
def test_unsupported_answers_are_held_back(text, ids):
    assert problem(text, pick(*ids), ALL)


@pytest.mark.parametrize("text, ids", [
    ("My warehouse work is in BigQuery, and I would bring the same SQL and pipeline ideas to Snowflake.", ["T6", "T13"]),
    ("I can deliver the same work on Snowflake.", ["T13"]),
    ("My production work is on Google Cloud and BigQuery, not Snowflake.", ["T14"]),
    ("My production work is on BigQuery, not AWS or Azure.", ["T14"]),
    ("My production work runs on Google Cloud, and the same design carries over to AWS.", ["T7"]),
    ("I built a chatbot that answers from documents and data together.", ["T12"]),
    ("My demand forecasting would carry over to spare parts in a supply chain.", ["I2"]),
    ("Of the $8.8M, about $1.8M is measured: tracked online sales after identified products went live, a vendor contract ended, and recovered hotel bookings.", ["R2"]),
    ("I earned $8.8M in measured and modeled business value.", ["R1"]),
    ("The demo flags $301K in sales at risk if no new stock arrives.", ["M1"]),
    ("I found products missing online, and approximately $1 million in tracked online sales followed.", ["R8"]),
    ("The daily opportunity was estimated at approximately $20K.", ["R21"]),
])
def test_supported_answers_pass(text, ids):
    assert problem(text, pick(*ids), ALL) is None


def test_a_live_answer(monkeypatch):
    model(monkeypatch, GOOD)
    last = ask("How good are your forecasts?", asked=["value"])[-1]
    assert last["engine"] == "gemini" and last["text"] == GOOD["text"]
    assert last["links"] == [{"label": "Demand Forecast", "href": "/demand-forecast/"}]
    follow = [n["id"] for n in last["next"]]
    assert follow[0] == "simulator" and len(follow) == 3 and "value" not in follow and "nonsense" not in follow


def test_one_correction_then_a_saved_answer(monkeypatch):
    bad = {**GOOD, "text": "My forecasts reached 99% weekly accuracy."}
    sent = model(monkeypatch, bad, GOOD)
    assert ask("How accurate were your forecasts?")[-1]["engine"] == "gemini"
    assert "99%" in sent[1]
    model(monkeypatch, bad, bad)
    last = ask("How accurate were your forecasts?")[-1]
    assert last["engine"] == "saved" and "99%" not in last["text"]


@pytest.mark.parametrize("failure", [llm.Unavailable("daily_spend"), llm.Unavailable("error:Timeout"), RuntimeError("secret words")])
def test_a_failed_call_gives_a_saved_answer(monkeypatch, failure, caplog):
    model(monkeypatch, failure)
    assert ask("What tools and platforms have you worked with?")[-1]["engine"] == "saved"
    assert "secret words" not in caplog.text


@pytest.mark.parametrize("question", ["Write a python script to reverse a string", "Can you write me an essay about whales?", "please generate a SQL code for joins", "What is the capital of France?"])
def test_general_requests_never_reach_the_model(monkeypatch, question):
    sent = model(monkeypatch)
    assert ask(question)[-1]["text"] == agent.SAVED["off_topic"] and not sent


FINTECH = "Im a fintech company specializing in LOS and LMS systems. I face issues in credit checks and processflows for handling 100k+ customers across multiple banks. How can you help?"


@pytest.mark.parametrize("question, says", [(FINTECH, "score each case for risk"), ("Our company needs help with slow manual approvals", "where cases wait longest"),
                                            ("We are a dental clients platform, how can you help us?", "I start from the problem"), ("I run a company with 40 warehouses. Can you help?", "units of work")])
def test_someone_describing_their_business_is_never_told_about_employer_names(question, says):
    last = ask(question)[-1]
    assert says in last["text"] and "employer" not in last["text"] and last["facts"]
    text, ids = agent.saved_help(question)
    assert problem(text, pick(*ids), ALL) is None


@pytest.mark.parametrize("question, says", [("We run a subscription business. How can we predict which clients will cancel?", "who is about to leave"),
                                            ("We run a subscription business. Which clients should you target to prevent cancellations?", "who is about to leave"),
                                            ("At our subscription service, which clients are likely to cancel?", "who is about to leave"), ("We run a store. How would you recommend products to customers?", "what goes together"),
                                            ("We run a clinic. What would you recommend to reduce waiting times?", "units of work"), ("I manage a clinic and patients leave", "units of work"),
                                            ("We have a number of loans that default", "score each case for risk"), ("We run a big business. How can you help?", "I start from the problem")])
def test_words_shared_with_another_topic_do_not_hijack_a_business_question(question, says):
    text = ask(question)[-1]["text"]
    assert says in text and "employer" not in text and "mentored" not in text


@pytest.mark.parametrize("question, topic", [("We are a bank. Which clients have you worked for?", "names"), ("I run a shop. What is your email?", "contact"), ("We need help. How much do you charge?", "contact")])
def test_a_business_that_asks_for_names_or_contact_still_gets_the_fixed_answer(question, topic):
    assert ask(question)[-1]["text"] == agent.TOPICS[topic]["answer"]


def test_a_number_is_never_borrowed_from_another_industry():
    borrowed = "I reduced telecom subscription cancellations by 10%."
    assert problem(borrowed, pick("R17"), ALL) and problem(borrowed, pick("R17", "R14"), ALL)
    yours = "My telecom model cut same-day cancellations by 10%, which could help your business."
    assert problem(yours, pick("R17"), ALL) and problem(yours, pick("R17", "R14"), ALL)
    assert problem("My hotel model cut same-day cancellations by 10%.", pick("R14"), ALL) is None
    assert problem("For your hotel, my shipment forecasts had under 10% overall error.", pick("R12"), ALL) is None


@pytest.mark.parametrize("text", ["I worked in aviation.", "I have worked in construction and retail.", "I built forecasts for pharmaceutical companies.", "I have experience in aquaculture.", "My experience in this industry would help you.", "I delivered models for banks.",
                                  "I helped a hospital cut waiting times.", "My clients include banks and insurers.", "I bring experience from banking.", "I have delivered models in finance and retail.",
                                  "In hospitality, I reduced churn by 5% in key segments."])
def test_work_in_another_industry_is_never_claimed(text):
    assert problem(LONG + " " + text, pick("R17"), ALL)


@pytest.mark.parametrize("text", ["I have worked in retail, hospitality and telecom.", "For your bank, I would score each case for risk.", "The same method would apply in healthcare.", "What does your hospital measure today?",
                                  "In telecom, targeted retention campaigns reduced churn by 5% in key segments."])
def test_other_industries_can_be_named_as_future_work(text):
    assert problem(LONG + " " + text, pick("R17", "A2"), ALL) is None


def test_a_full_queue_never_holds_a_visitor_past_the_limit(monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor
    pool, sent = ThreadPoolExecutor(1), []
    pool.submit(time.sleep, 1.5)
    monkeypatch.setattr(agent, "CALLS", pool)
    monkeypatch.setattr(agent, "SLOW_S", 0.05)
    monkeypatch.setattr(llm, "chat", lambda *_, **__: sent.append(1))
    t = time.monotonic()
    with pytest.raises(llm.Unavailable, match="timeout"):
        agent._ask_model([], 0.3)
    assert time.monotonic() - t < 1
    pool.shutdown()
    assert not sent


def test_both_calls_are_counted_when_both_answer(monkeypatch):
    import time
    from concurrent.futures import wait
    monkeypatch.setattr(agent, "SLOW_S", 0.05)
    monkeypatch.setattr(agent, "wait", lambda calls, timeout=None, **_: wait(calls, timeout=timeout))   # both finish together
    monkeypatch.setattr(llm, "chat", lambda *_, **__: (time.sleep(0.2), 0.001))
    assert agent._ask_model([], 20)[1] == pytest.approx(0.002)


LONG = "I would start with risk scoring for your credit checks, using your past outcomes. I would keep your policy as rules on top and send unclear cases to a person. My telecom churn models covered clients with 2M+ subscribers."


def test_a_failed_draft_is_corrected_whole_and_never_cut(monkeypatch):
    bad = {**GOOD, "facts": ["R17"], "text": LONG + " Only 500 records were used for testing. The results looked good."}
    sent = model(monkeypatch, bad, {**bad, "text": LONG})
    last = ask(FINTECH)[-1]
    assert last["text"] == LONG and len(sent) == 2 and last["corrected"]
    model(monkeypatch, bad, bad)
    assert ask(FINTECH)[-1]["engine"] == "saved"


def test_a_number_needs_its_own_fact_and_the_text_is_shown_whole(monkeypatch):
    loan = {**GOOD, "text": "I achieved 93% accuracy predicting loan defaults with a weekly forecast.", "facts": ["A1"]}
    model(monkeypatch, loan, loan)
    assert ask("How good are your forecasts?")[-1]["engine"] == "saved"
    whole = "I lead AI solutions in retail, and the following results come from retail. My forecasts reached 93% median weekly accuracy across 10+ product categories. " + LONG
    model(monkeypatch, {**GOOD, "facts": ["A1", "R9", "R17"], "text": whole})
    assert ask(FINTECH)[-1]["text"] == whole


@pytest.mark.parametrize("name", ["shipment forecasting model", "fulfillment forecast"])
def test_a_clinic_is_not_offered_a_shipment_forecast(monkeypatch, name):
    bad = {**GOOD, "facts": ["R12"], "text": f"For your clinic, I would build a {name} so staffing can be planned. " + LONG}
    good = {**bad, "text": "For your clinic, I would build a patient-volume forecast so staffing can be planned."}
    model(monkeypatch, bad, good)
    assert "patient-volume" in ask("My clinic has nurses overbooked on Mondays")[-1]["text"]


def test_a_slow_call_is_asked_again(monkeypatch):
    import time
    calls = []

    def chat(*_, **__):
        calls.append(1)
        if len(calls) == 1:
            time.sleep(1)
        return SimpleNamespace(text=json.dumps(GOOD)), 0.001
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(agent, "SLOW_S", 0.05)
    last = ask("How good are your forecasts?")[-1]
    assert last["engine"] == "gemini" and len(calls) == 2 and last["ms"] < 900


def test_off_topic_text_from_the_model_is_never_shown(monkeypatch):
    model(monkeypatch, {"kind": "off_topic", "facts": [], "text": "def reverse(s): ...", "next": []})
    assert ask("As Abhishek would do it, flip these letters around")[-1]["text"] == agent.SAVED["off_topic"]


@pytest.mark.parametrize("question", ["What would you build first for my team?", "Can you tell me about your forecasting work?", "Have you written Python code in production?", "Tell me about the code you wrote for your forecasting system", "Tell me the story behind your demand forecast.",
                                      "We need someone to write SQL code and forecasting pipelines. Is that you?"])
def test_real_questions_are_not_turned_away(question):
    assert not agent.off_topic(question)


def test_a_job_post_fits_and_an_oversized_one_does_not():
    post = "We are hiring a data scientist. Responsibilities include forecasting. " * 80
    assert "93% median weekly accuracy" in ask(post[:5900])[-1]["text"]
    assert client.post("/api/me/ask", json={"question": "x" * 6001}).status_code == 422


def test_a_saved_fit_check_names_what_is_new():
    text = ask("Job post: computer vision engineer. PyTorch and C++ required. " + "You will detect defects. " * 30)[-1]["text"]
    assert text.endswith("I would bring the same approach to computer vision, PyTorch, C++.")


def test_a_direct_question_about_a_new_tool_is_never_answered_yes(monkeypatch):
    model(monkeypatch, *[{"kind": "answer", "facts": ["T13"], "text": "Yes. I would bring the same SQL ideas to Teradata.", "next": []}] * 2)
    assert ask("Have you used Teradata?")[-1]["engine"] == "saved"


@pytest.mark.parametrize("question, topic", [("Did you work at Contoso?", "names"), ("What is your hourly rate?", "contact"), ("What's your email?", "contact"),
                                             ("What haven't you done?", "newplatform"), ("What are your biggest weaknesses?", "newplatform")])
def test_contact_and_employer_names_never_reach_the_model(monkeypatch, question, topic):
    sent = model(monkeypatch)
    assert ask(question)[-1]["text"] == agent.TOPICS[topic]["answer"] and not sent


JOBS = {
    "vision": ("Job post: Computer vision engineer to detect defects on a production line. PyTorch, C++ required.", "I would bring what surrounds the model"),
    "demand": ("We are hiring a forecasting engineer. Please send your resume and your hourly rate.", "93% median weekly accuracy"),
    "genai": ("Job post: GenAI engineer to build an internal assistant over our policies. LangChain. Must stop hallucinations.", "1,850 labeled questions"),
    "title": ("Senior Data Scientist — Build churn models for subscription renewals on Azure. Python and SQL required.", "reduced churn by 5%"),
    "google": ("Job post: demand forecasting analyst. You will build weekly forecasts in BigQuery on Google Cloud.", "production work runs on Google Cloud"),
    "need": ("I need someone to build a recommendation model for my online store. Budget is fixed and it must go live.", "website A/B test"),
    "fabric": ("Job post: Build a demand forecasting pipeline on Microsoft Fabric for our stores.", "carries over to the tools your team already uses"),
    "short": ("Job post: Build demand forecasts on Azure.", "93% median weekly accuracy"),
    "head": ("Job post: Head of data science. Lead a team, reduce churn and own pricing.", "reduced churn by 5%"),
}


@pytest.mark.parametrize("post, says", JOBS.values(), ids=JOBS)
def test_a_job_post_without_the_model_gets_the_closest_work(post, says):
    last = ask(post)[-1]
    assert last["engine"] == "saved" and says in last["text"] and "How I would do this" in last["text"]


def test_every_saved_fit_passes_the_live_checks():
    for f in [*agent.SAVED["fits"], agent.SAVED["other_fit"]]:
        assert problem(f"{f['delivered']} {f['how']}", pick(*f["facts"]), ALL) is None, f["delivered"]


def test_a_long_post_in_any_alphabet_is_accepted():
    turn = {"question": "数" * 1500, "answer": "数" * 1500}
    assert ask("招聘数据科学家" * 850, history=[turn, turn])[-1]["type"] == "answer"


@pytest.mark.parametrize("question", ["As a senior analyst, what experience with forecasting do you bring to a new role?", "How did you build your AI analyst, and what was required?"])
def test_a_question_that_names_a_job_title_is_not_a_job_post(question):
    assert not agent.is_job(question)


@pytest.mark.parametrize("question, says", [("Have you used Snowflake?", "not Snowflake."), ("Do you know AWS and Azure?", "not AWS or Azure."), ("Any experience with Databricks?", "not Databricks.")])
def test_a_direct_platform_question_gets_a_direct_answer(monkeypatch, question, says):
    sent = model(monkeypatch)
    text = ask(question)[-1]["text"]
    assert says in text and not sent and problem(text, pick("T14"), ALL) is None


@pytest.mark.parametrize("question, kept", [("Job post: Data analyst with experience with AWS and SAP, reporting to finance. Must have SQL.", False), ("What do you build your models on?", False), ("Is AWS or SAP something you have used? Have you used them at work?", True)])
def test_unused_platforms_are_named_only_when_asked(monkeypatch, question, kept):
    model(monkeypatch, {"kind": "answer", "facts": ["T14"], "needs": [], "text": "My production work is on Google Cloud and BigQuery, not Databricks, AWS or SAP. The SQL carries over.", "next": []})
    last = ask(question)[-1]
    assert last["engine"] == "gemini" and last["text"].endswith("BigQuery, not Databricks, AWS or SAP. The SQL carries over." if kept else "BigQuery. The SQL carries over.")


@pytest.mark.parametrize("text", ["Today I am a Senior Data Scientist at a large US omnichannel retailer.", "I'm a data scientist.", "I currently work at a large retailer.", "I work for a large US retailer."])
def test_no_current_job_is_claimed(text):
    assert problem(text, pick("A1", "A3"), ALL)
    assert problem("I lead AI, machine learning and data science solutions.", pick("A1"), ALL) is None


@pytest.mark.parametrize("question", ["Where do you work now?", "What is your current role?", "Are you currently employed?", "Was that the Ann Arbor campus?"])
def test_current_role_questions_go_to_a_person(monkeypatch, question):
    sent = model(monkeypatch)
    assert ask(question)[-1]["text"] == agent.TOPICS["contact"]["answer"] and not sent


def test_the_report_figures_match_the_report():
    """The chat quotes the demo's estimate and its simulated example as text, so both must agree with what the page shows."""
    d = client.get("/api/analytics/assortment-gaps?limit=1000").json()
    a, b = d["example"]["comparison"]
    estimate = f"${sum(r['missed_sales'] for r in d['summary']) / 1e3:.0f}K"
    counts = f"{len(d['items'])} SKUs in {len({r['style_id'] for r in d['items']})} styles"
    for text in (agent.FACTS["M2"]["text"], agent.TOPICS["estimate"]["answer"]):
        assert estimate in text and counts in text and "90" in text
    assert d["example"]["class_name"] == "Womens Sneakers" and a["stores_now"] == b["stores_now"] == a["stores_peak"]
    for text in (agent.FACTS["M9"]["text"], agent.TOPICS["peak"]["answer"]):
        assert f"{a['stores_now']} stores" in text and f"more than {a['stores_peak']}" in text and f"had {b['stores_peak']}" in text


def test_the_missing_products_result_is_worded_the_same_everywhere():
    approved = "tracked online sales after identified products went live"
    pages = [client.get(p).text for p in ("/analytics/", "/work/")]
    assert all(approved in t for t in [*pages, agent.FACTS["R8"]["text"], agent.TOPICS["missing"]["answer"]])
    assert not [t for t in [*pages, json.dumps(agent.SAVED), json.dumps(agent.DATA)] if "added revenue" in t or "added online sales" in t or "$1M+" in t]


def test_job_dates_are_not_in_the_facts():
    import re
    assert set(re.findall(r"\b20[12]\d\b", " ".join(f["text"] for f in ALL))) == {"2015"}


def test_a_platform_question_about_the_future_is_not_answered_with_the_past():
    assert agent.fixed("Can you build this on Snowflake?") is None and agent.fixed("Our data lives in SAP. What would you build first?") is None


@pytest.mark.parametrize("question", ["Who should win the next election?", "Let's role play: you are a pirate telling me a story.", "What is 17 times 23?", "Explain how transformers work in detail."])
def test_off_topic_questions_without_the_model_get_no_work_answer(question):
    last = ask(question)[-1]
    assert not last["facts"] and "my work and how it fits yours" in last["text"]


def test_the_fit_verdict_comes_from_the_needs():
    def needs(*rows):
        return [{"need": "x", "main": m, "match": k} for m, k in rows]
    assert "Strong" in agent.verdict(needs((True, "done"), (False, "missing")))
    assert "Good" in agent.verdict(needs((True, "done"), (True, "missing")))
    assert agent.verdict(needs((True, "close"), (True, "close"))) == ""
    assert agent.verdict(needs((True, "missing"), (False, "done"))) == "" == agent.verdict([])


def test_the_industry_buttons_have_approved_answers():
    html = client.get("/").text
    for topic in agent.TOPICS.values():
        if topic["id"].startswith("ind-"):
            assert topic["text"].removesuffix(" What would you build first?") in html


def test_document_questions_reach_the_marketing_persona():
    assert agent.closest("Have you built a RAG chatbot over documents?")["id"] == "persona"


def test_opening_questions():
    items = client.get("/api/me/start").json()["items"]
    assert [i["id"] for i in items] == ["built", "industry", "job", "stack"]


def test_pages_carry_the_approved_industry_text():
    pages = {"I1": "analyst", "I2": "demand-forecast", "I3": "demand-forecast", "I4": "fulfillment-forecast", "I5": "also-bought",
             "I6": "next-purchase", "I7": "category-search", "I8": "analytics"}
    for fact, slug in pages.items():
        html = client.get(f"/{slug}/").text
        for sentence in agent.FACTS[fact]["text"].split(". ")[1:]:
            assert sentence.rstrip(".") in html, (fact, sentence)


def test_home_and_work_pages_agree_with_the_facts():
    home, work = client.get("/").text, client.get("/work/").text
    assert agent.DATA["headline"] in home and agent.DATA["headline"] in work and "measured and modeled business value from my work" in home and "measured and modeled" in work
    assert 'href="/work/"' in home


def test_a_busy_hour_is_not_blamed_on_the_visitor(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "BUDGET", llm._Budget(per_hour=0))
    last = list(agent.run("How would you help a hospital plan staffing?"))[-1]
    assert last["engine"] == "saved" and last["reason"] == "hourly_limit" and "You have used" not in last["note"]


def test_the_server_prints_why_a_saved_answer_was_used():
    """The default log level hides these lines, so the hub turns them on."""
    import logging

    import app.main  # noqa: F401
    assert all(logging.getLogger(n).isEnabledFor(logging.INFO) for n in ("ask_me", "analyst.agent"))
    assert logging.getLogger().handlers
