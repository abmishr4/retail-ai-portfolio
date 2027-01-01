import json
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app
from ask_me import agent
from ask_me.checks import also_cited, problem, unbacked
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
    assert topic["id"] == "contact" or unbacked(topic["answer"], pick(*topic["facts"])) is None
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
    assert last["links"] == [{"label": "Demand Forecast", "href": "/demand-forecast/", "line": "Inspect 120 days of forecast sales and the stock at risk. Sample data."}]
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
    assert ask("Have you used Teradata or anything like it? We have a lot of it?")[-1]["engine"] == "saved"
    assert ask("Have you used Teradata?")[-1]["text"].startswith("My production work is on Google Cloud and BigQuery, and the work I have published here does not show Teradata.")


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
        assert checked(f"{f['delivered']} {f['how']}", *f["facts"]) is None, f["delivered"]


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


def test_an_industry_question_gets_its_approved_answer():
    industries = [x for x in agent.TOPICS.values() if x["id"].startswith("ind-")]
    assert industries
    for topic in industries:
        assert ask(topic["text"])[-1]["text"] == topic["answer"], topic["id"]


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
    assert agent.DATA["headline"] in home and agent.DATA["headline"] in work and "in measured and modeled business value" in home and "measured and modeled" in work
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


# ---- role, reasons and honest gaps ----
def checked(text, *ids):
    """Every check a live answer goes through."""
    return problem(text, pick(*ids), ALL) or unbacked(text, pick(*ids))


@pytest.mark.parametrize("text, ids", [
    ("I led data science and data engineering teams, and I did the work.", ["L1", "L2"]),
    ("Both. I led the teams and did the work. I tested the AI analyst on 1,850 labeled questions and cut its error rate from 21% to 4.2%.", ["L1", "L2", "R6"]),
    ("I was hands-on. I led the engineering teams and did the work, including code reviews and model reviews.", ["L1", "L2", "A7"]),
    ("I haven't shared that detail.", []),
    ("I haven't shared how long it took. My forecasts were refreshed daily and replaced manual workflows.", ["R9"]),
    ("I haven\u2019t shared who labeled them, but I tested the analyst on 1,850 labeled questions.", ["R6"]),
    ("I haven't shared why Gemini was picked. I would choose a model by testing it on labeled questions from your team.", ["T8", "R6"]),
    ("I chose association rules plus SVD because the top-four picks were similar and refreshes were cheaper and faster.", ["T2"]),
    ("A single model beat the stacked forecast, so I shipped the single model.", ["W2"]),
    ("I changed the target from revenue to shipments per order so that the forecast matched the real workload.", ["R13"]),
    ("I kept AI away from the math: the model picks what to look up and code does the sums.", ["W3"]),
    ("For a smaller client, I would start with association rules because they are cheap to refresh.", ["T2"]),
    ("In production, merchandisers reviewed audit findings before changes went out.", ["P6"]),
    ("The recommendations ran weekly, and a release had to pass a backtest first.", ["P5"]),
    ("I built an in-house recommendation engine. It was better than the vendor's, delivering 5% more units per order in a 50/50 website A/B test.", ["R7"]),
    ("I built the AI analyst on Gemini, BigQuery and FastAPI. It gave faster answers, typically under 12 seconds instead of 2 to 3 days.", ["T1", "R5"]),
    ("I used Gemini on Vertex AI and kept LLMs away from arithmetic because code computes the figures.", ["T1", "W3"]),
    ("For your dental clinic's waiting times, my first step would be forecasting visits.", ["I4", "R12"]),
    ("If I started with your messy spreadsheets and manual approvals, I would automate the slowest step first.", ["R18", "I8"]),
    ("I lead AI and data science solutions end to end, from the business problem to a working product.", ["A1"]),
    ("In telecom, I moved 100+ SQL and Excel workflows into Python pipelines to save 200 hours a month.", ["R18"]),
    ("I built an AI customer persona in Microsoft Copilot so that the marketing team could test messaging and compare offers before a campaign.", ["R19"]),
    ("I dropped the stacked forecast because a simpler model performed better.", ["W2"]),
    ("I kept AI away from the math because code does the sums.", ["W3"]),
    ("The demo runs entirely on synthetic data.", ["T10", "M8"]),
    ("My forecasts were refreshed daily and used across merchandising, finance, buying, promotion and revenue planning.", ["R9", "R10"]),
    ("Customer-level recommendations ran every week, and a release had to pass a backtest first.", ["P5"]),
    ("I haven't shared how long the finance planning work took.", []),
    ("For your team's weekly planning, I would start with a demand forecast.", ["I2"]),
    ("I haven't shared who labeled the 1,850 questions.", ["R6"]),
    ("I never let the model write the numbers itself. The model chooses what to look up, code computes the figures, and checks trace every number.", ["T1", "W3"]),
    ("That approach would carry over to clinic staffing. I forecasted shipments across 300+ stores and five fulfillment types, with under 10% overall error, and what changes for a clinic are the unit of work and the shift rules.", ["R12", "I4"]),
    ("The customer-level next-purchase recommendations ran weekly, and a release had to pass a backtest first.", ["P5"]),
    ("I do not always reach for an LLM.", ["W5"]),
    ("My customer-level next-purchase recommendations ran weekly and had a backtest before each release.", ["P5"]),
    ("In telecom, I switched 100+ SQL and Excel workflows to Python pipelines, saving 200 hours a month.", ["R18"]),
    ("In telecom, I moved 100+ SQL and Excel workflows into Python pipelines, saving 200 hours every month.", ["R18"]),
    ("My demand forecasts were refreshed each day.", ["R9"]),
    ("I chose Gemini for the AI analyst.", ["T1", "T8"]),
    ("I have led and mentored data scientists and data engineers through code reviews and sprint planning.", ["A7"]),
    ("I built forecasts that teams used for buying and planning.", ["R9", "R10"]),
    ("In telecom, I trained churn models for clients with 2M+ subscribers.", ["R17"]),
    ("I would train your team to run the forecasts and hand over the pipelines.", ["W6", "N1"]),
    ("Where direct purchase history was thin, SVD helped find candidates.", ["T2"]),
    ("For your messy store data, I would start with pipelines that clean and match records.", ["R20", "N1"]),
    ("I haven't shared what the biggest problem was. The forecasts replaced manual and legacy workflows.", ["R9"]),
    ("I haven't shared who I hired. I led and mentored data scientists and data engineers.", ["A7"]),
    ("My hardest call was dropping a stacked forecast I had built, because a single model beat it.", ["W2"]),
    ("I keep the work tied to one decision someone has to make, and get a small version working on real data. I haven't shared a specific example.", ["W1", "W6"]),
    ("The Fulfillment Forecast demo shows 48% more packing work in stores next week.", ["M7"]),
    ("About $1.8M is measured: tracked online sales, an outside vendor's contract that ended, and recovered hotel bookings. About $7M is modeled.", ["R2"]),
    ("My production work runs on Google Cloud. I would apply the same design on your AWS setup.", ["T7"]),
    ("My production work runs on Google Cloud, and the same design transfers cleanly to your Snowflake setup.", ["T7", "T13"]),
    ("Your messy store data is where I would start, with pipelines that clean and match records.", ["R20", "N1"]),
    ("I start from a business problem and ship the simplest model that wins.", ["W6", "W2"]),
    ("I compared managed models and neural networks, and I selected a winner for each division.", ["P2"]),
    ("My demand forecasts reached 93% median weekly accuracy across 10+ product categories, with teams using them for merchandising, finance and buying.", ["R9", "R10"]),
    ("In the sample data, packing work is 48% higher next week.", ["M7"]),
    ("In telecom, targeted retention campaigns reduced churn by 5% in key segments.", ["R17"]),
    ("My cancellation-risk model cut same-day cancellations by 10% across a 10,000+ property network.", ["R14"]),
    ("About $1.8M of the $8.8M is measured, from tracked online sales, a vendor contract that ended and recovered hotel bookings, and about $7M is modeled, from decisions teams made with my forecasts and AI analyst.", ["R1", "R2"]),
    ("I led and mentored data science and data engineering teams while staying hands-on with the work.", ["L1", "L2", "A7"]),
    ("I built AI solutions and led data science teams.", ["A1", "L1", "L2"]),
    ("I built the AI analyst and mentored data scientists.", ["T1", "A7"]),
    ("I built a chatbot the marketing team uses to test messaging before a campaign.", ["R19", "T12"]),
    ("The measured part is about $1.8M, and the modeled part is about $7M from decisions teams made with my forecasts and AI analyst.", ["R2"]),
    ("About $1.8M is measured, and another $7M is modeled from my forecasts and AI analyst.", ["R2"]),
    ("For messy or scattered data, I would start with pipelines that clean and match records.", ["R20", "W6"]),
    ("My demand forecasts reached 93% median weekly accuracy across 10+ product categories, with merchandising, finance and buying relying on them.", ["R9", "R10"]),
    ("In hospitality, my ML targeting and segmentation for 500K+ lapsed users lifted booking recovery by 15% compared with rule-based campaigns.", ["R15"]),
    ("I mentored data scientists and data engineers through model reviews, sprint planning, and checks before executive demos, while doing the work alongside them.", ["A7", "L2"]),
])
def test_supported_claims_and_honest_gaps_pass(text, ids):
    assert checked(text, *ids) is None


@pytest.mark.parametrize("text, ids", [
    ("I personally wrote every line of the AI analyst.", ["T1", "L2"]),
    ("I built the AI analyst on my own.", ["T1", "L2"]),
    ("I was the only engineer on the AI analyst.", ["T1", "L2"]),
    ("I owned the AI analyst end to end.", ["T1", "L1"]),
    ("I owned the recommendation engine.", ["R7", "L1"]),
    ("I wrote the forecasting pipeline myself.", ["L2", "R9"]),
    ("I was responsible for the whole recommendation engine.", ["R7", "L1"]),
    ("I chose Gemini because it was the cheapest and most accurate for our data.", ["T1", "T8"]),
    ("I chose Gemini because refreshes were cheaper and faster.", ["T1", "T2"]),
    ("I chose Gemini. It was the cheapest option.", ["T8"]),
    ("It was the cheapest option, so I chose Gemini.", ["T8"]),
    ("I picked BigQuery for its speed.", ["T6"]),
    ("I cut its error rate from 21% to 4.2% by adding retrieval and better prompts.", ["R6"]),
    ("I run a weekly demo with every client and write a decision log.", ["A8"]),
    ("I always pair junior engineers with a senior reviewer.", ["A7"]),
    ("When stakeholders disagree, I run a vote and document the dissent.", ["A8"]),
    ("I monitored drift with automated alerts and retrained when accuracy dropped.", ["R9"]),
    ("I haven't shared that, but I built it single-handedly.", ["L2"]),
    ("I haven't shared my SAP work.", ["N2"]),
    ("I haven't shared that, and I have no experience with SAP.", ["N2"]),
    ("I haven't shared that detail. I haven't shared who did it.", ["L2"]),
    ("I haven't shared my work at Contoso.", ["A3"]),
    ("I haven't shared my email someone@example.com.", ["N4"]),
    ("I haven't shared my phone 555-123-4567.", []),
    ("I haven't shared why it took 6 months.", []),
    ("I haven't shared how long it took because we shipped it in two weeks.", []),
    ("Because it was faster and cheaper, I chose Gemini on Vertex AI.", ["T1", "T8"]),
    ("I chose BigQuery for fast SQL queries on the cloud data warehouse.", ["T6", "P1"]),
    ("I chose Gemini to keep latency low on the AI analyst.", ["T1", "T8"]),
    ("I've used Gemini because it was the fastest option on Vertex AI.", ["T1", "T8"]),
    ("My team chose Gemini because it was cheaper than other models.", ["T8", "L1"]),
    ("I led data science and data engineering teams and owned the demand forecasts.", ["L1", "R9"]),
    ("I have owned the demand forecasts.", ["L1", "R9"]),
    ("My team handled the BigQuery pipelines and FastAPI, and I focused on the Gemini prompts and governed metric definitions.", ["L1", "T1"]),
    ("I built the whole recommendation engine.", ["L2", "R7"]),
    ("I built all of it.", ["L2"]),
    ("I cut its error rate from 21% to 4.2% thanks to governed metric definitions and code checks.", ["R6", "T1"]),
    ("I cut the error rate from 21% to 4.2% through prompt engineering and retrieval.", ["R6", "T9"]),
    ("By adding retrieval and better prompts, I cut the AI analyst's error rate from 21% to 4.2%.", ["R6", "T9"]),
    ("I ran weekly code reviews and sprint planning with the team.", ["R9", "A7"]),
    ("The AI analyst was retrained weekly.", ["T1"]),
    ("I hold quarterly reviews with VP and C-level stakeholders.", ["A7", "A8"]),
    ("The error rate fell from 21% to 4.2% once we added metric definitions.", ["R6", "T1"]),
    ("We went with BigQuery since it was already in place.", ["T6"]),
    ("Gemini gave us the best accuracy in testing, so we kept it.", ["T8"]),
    ("I hold a retrospective after each release.", ["A7"]),
    ("I designed the architecture and my engineers implemented it.", ["L1", "A7"]),
    ("I chose BigQuery so we could run queries faster.", ["T6"]),
    ("I'd built the whole forecasting pipeline myself.", ["L2", "R9"]),
    ("So business leaders could get answers quickly, I personally owned the AI analyst end to end.", ["R5", "T1", "L1"]),
    ("I cut the AI analyst's error rate from 21% to 4.2% with governed metric definitions and code checks.", ["R6", "T1"]),
    ("I cut the AI analyst's error rate from 21% to 4.2% because I added governed metric definitions.", ["R6", "T1"]),
    ("I cut the error rate by adding retrieval, going from 21% to 4.2%.", ["R6", "T9"]),
    ("Our data was already on Google Cloud, so I chose BigQuery.", ["T6", "T7"]),
    ("I picked BigQuery to keep everything on Google Cloud.", ["T6", "T7"]),
    ("My team built the BigQuery pipelines and FastAPI. I focused on the Gemini prompts and governed metric definitions.", ["L1", "T1"]),
    ("I led data science and data engineering teams and was responsible for the demand forecasts.", ["L1", "R9"]),
    ("My demand forecasts were refreshed daily, and I held monthly reviews with stakeholders.", ["R9", "A8"]),
    ("I retrained the demand forecasts every two weeks.", ["R9"]),
    ("I ran annual architecture reviews with the team.", ["A7"]),
    ("I haven't shared why I chose Gemini for its low cost.", []),
    ("I haven't shared how I got $8.8M from telecom.", []),
    ("I used BigQuery because my production work runs on Google Cloud, where it serves as the scalable data warehouse powering pipelines, reporting, and AI analyst workflows.", ["T1", "T6", "T13"]),
    ("The model was picked to handle multi-turn conversation and governed metric definitions.", ["T1"]),
    ("I cut its error rate from 21% to 4.2% on 1,850 labeled questions. I achieved this through retrieval, labeled benchmarks and guards.", ["R6", "T9"]),
    ("I led data science teams, and I did the work. That meant writing the Python and SQL pipelines myself.", ["L1", "L2", "T6"]),
    ("I built recommendations that beat a vendor's by 5% in units per order. In production, they ran weekly.", ["R7", "P5"]),
    ("I chose Gemini for multi-turn conversation and governed metric definitions.", ["T1", "T8"]),
    ("BigQuery was used because our production data runs on Google Cloud.", ["T6", "T7"]),
    ("I cut the AI analyst's error rate from 21% to 4.2% via governed metric definitions.", ["R6", "T1"]),
    ("I cut the AI analyst's error rate from 21% to 4.2% with schema-constrained output and evaluation.", ["R6", "T9"]),
    ("I was directly responsible for the demand forecasts.", ["L1", "R9"]),
    ("I took ownership of the demand forecasts.", ["L1", "R9"]),
    ("I led the architecture and my engineers built the pipelines.", ["L1", "A7", "T7"]),
    ("I built a recommendation engine that beat the outside vendor by 5% in units per order. A release had to pass a backtest first.", ["R7"]),
    ("Gemini won our internal bake-off.", ["T8"]),
    ("The team pushed back at first, and we settled it with a test.", ["A7"]),
    ("The forecasts were my idea, and leadership funded them.", ["R9", "A8"]),
    ("I hired and trained the whole data team.", ["A7", "L1"]),
    ("I led data science and data engineering teams, and I hired and trained most of them.", ["L1", "A7"]),
    ("I built the data science team from the ground up.", ["A7", "L1"]),
    ("The engineers on the team were people I had hired.", ["L1"]),
    ("We trained new data scientists on forecasting.", ["A7", "R9"]),
    ("I put together a team of data scientists and engineers.", ["A7"]),
    ("Our biggest problem was poor data quality in the stores.", ["R9"]),
    ("The main challenge was messy store data.", ["R9"]),
    ("We struggled with inconsistent store records.", ["R8"]),
    ("Store data was often incomplete, which made forecasting hard.", ["R9"]),
    ("Poor store data quality held us back the most.", ["R9", "R10"]),
    ("When requirements changed on the forecasting project, I renegotiated the scope with finance.", ["R10"]),
    ("I forecast shipment and packing work across 300+ stores.", ["R12"]),
    ("About $1.8M is modeled from my forecasts.", ["R2"]),
    ("About $7M is measured, from recovered hotel bookings.", ["R2"]),
    ("I built my forecasting work on AWS and Google Cloud.", ["T7"]),
    ("I trained and mentored data scientists and data engineers.", ["A7"]),
    ("I created the data science and data engineering teams.", ["L1", "A7"]),
    ("I trained the merchants to use the missing-products reports.", ["R4", "R8", "P7"]),
    ("I built the demand forecasting team from three analysts.", ["L1", "R9"]),
    ("Data quality was a big challenge on the demand forecasts.", ["R9"]),
    ("We ran into resistance from store managers on the shipment forecast.", ["R12"]),
    ("I was the owner of the demand forecasts across 10+ product categories.", ["L1", "R9"]),
    ("I was primarily responsible for the demand forecasts.", ["L1", "R9"]),
    ("I chose Gemini for multi-turn conversation in production.", ["T1", "T8"]),
    ("We went with Gemini for multi-turn conversation.", ["T1", "T8"]),
    ("Better prompts brought the AI analyst's error rate down from 21% to 4.2%.", ["R6"]),
    ("I tested the AI analyst on 1,850 labeled questions, and better prompts cut its error rate from 21% to 4.2%.", ["R6"]),
    ("I focused on modeling, while the data engineers owned the BigQuery pipelines.", ["L1", "T6"]),
    ("I built forecasts that reached 93% median weekly accuracy across 10+ product categories, contributing to $8.8M in measured and modeled business value.", ["R9", "R1"]),
    ("I later used two-tower neural networks and association rules plus SVD for customer-level next-purchase recommendations that ran weekly.", ["T2", "P5"]),
    ("I trained the marketing team to use the Copilot persona.", ["R19"]),
    ("I built a strong team of data scientists and data engineers.", ["L1", "A7"]),
    ("The hardest part of my demand forecasts was getting buy-in from merchandising and finance.", ["R9", "R10"]),
    ("I cut the AI analyst's error rate from 21% to 4.2% with the governed metric definitions and code checks.", ["R6", "T1"]),
    ("Governed metric definitions and code checks cut the AI analyst's error rate from 21% to 4.2%.", ["R6", "T1"]),
    ("I chose Gemini for multi-turn conversation and governed metric definitions on the AI analyst.", ["T1", "T8"]),
    ("We went with Gemini to support multi-turn conversation.", ["T1", "T8"]),
    ("I had ownership of the demand forecasts across 10+ product categories.", ["L1", "R9"]),
    ("My team maintained the BigQuery pipelines while I built the AI analyst.", ["L1", "T1"]),
    ("About $1.8M of the $8.8M is modeled from my forecasts and AI analyst.", ["R1", "R2"]),
    ("About $1.8M of the $8.8M is modeled from my forecasts and AI analyst, and about $7M is measured from recovered hotel bookings.", ["R1", "R2"]),
])
def test_invented_claims_are_held_back(text, ids):
    assert checked(text, *ids)


@pytest.mark.parametrize("text, cited, added", [
    ("I haven't shared how many people were on my team. I led data science and data engineering teams, and I did the work.", [], {"L1", "L2"}),
    ("I work directly with VP and C-level stakeholders to pick the problem, build the business case and frame the return.", ["N5"], {"A8"}),
    ("I chose Gemini because it was the cheapest.", ["T8"], set()),
    ("I lead AI, machine learning and data science solutions, from the business problem to a working product.", ["W2"], {"A1"}),
    ("I won an award for my forecasts.", [], set()),
    ("My customer-level next-purchase recommendations ran weekly in production, and I used purchase history to find the right products.", ["T3", "P5"], set()),
    ("For your online store inventory and price rules, I would start from one decision and get a small version working on real data.", ["W1", "W6"], set())])
def test_a_true_statement_gets_the_source_the_model_forgot(text, cited, added):
    assert {f["id"] for f in also_cited(text, pick(*cited), ALL)} == added | set(cited)


def test_no_fact_or_saved_answer_is_taken_for_an_invented_claim():
    assert not {f["id"]: why for f in ALL if (why := unbacked(f["text"], [f]))}
    assert not {t["id"]: why for t in agent.TOPICS.values() if t["facts"] and t["id"] != "contact" and (why := unbacked(t["answer"], pick(*t["facts"])))}


@pytest.mark.parametrize("text, ids", [
    ("I designed the AI analyst.", ["T1"]),
    ("Leadership funded the forecasts after one demo.", ["R9", "A8"]),
])
def test_claims_about_design_credit_and_events_need_a_fact(text, ids):
    assert checked(text, *ids)


def test_an_invented_reason_is_corrected_before_anyone_sees_it(monkeypatch):
    bad = {**GOOD, "facts": ["T8"], "text": "I chose Gemini because it was the cheapest."}
    sent = model(monkeypatch, bad, {**bad, "text": "I haven't shared why I picked it. My production work is with Gemini."})
    last = ask("Why Gemini?")[-1]
    assert last["engine"] == "gemini" and last["corrected"] and last["text"].startswith("I haven't shared why") and "no cited fact gives that reason" in sent[1]


def test_an_unpublished_detail_is_admitted_and_not_talked_around(monkeypatch):
    around = {**GOOD, "facts": ["T6", "T7"], "text": "My production work runs on Google Cloud and BigQuery."}
    sent = model(monkeypatch, around, {**around, "text": "I haven't shared why I picked BigQuery. My production work runs on Google Cloud."})
    last = ask("Why BigQuery?")[-1]
    assert last["text"].startswith("I haven't shared why") and last["corrected"] and "say so first" in sent[1]
    model(monkeypatch, around, around)
    assert ask("Why BigQuery?")[-1]["engine"] == "gemini"   # asked for once; a true answer is still shown


def test_a_long_answer_is_asked_for_once_more_and_then_shown(monkeypatch):
    long = {**GOOD, "text": " ".join([GOOD["text"]] * 9)}
    model(monkeypatch, long, GOOD)
    assert ask("How good are your forecasts?")[-1]["text"] == GOOD["text"]
    model(monkeypatch, long, long)
    assert ask("How good are your forecasts?")[-1]["engine"] == "gemini"
    sent = model(monkeypatch, long)
    assert ask("We run a shop. How can forecasts help us?")[-1]["engine"] == "gemini" and len(sent) == 1


def test_the_model_sees_the_last_two_turns_and_every_fact(monkeypatch):
    sent = model(monkeypatch, GOOD)
    ask("Why that approach?", history=[{"question": "What did you own?", "answer": "The first answer."}, {"question": "And then?", "answer": "The second answer."}])
    assert "The first answer." in sent[0] and "The second answer." in sent[0]
    assert all(f["text"] in agent.system_prompt() for f in ALL) and "earlier_conversation" in agent.system_prompt()


READY = "These are ready"


@pytest.mark.parametrize("question, topic", [
    ("How long did the AI analyst take to build?", None), ("How do you handle changing requirements?", "changes"), ("Tell me about a time requirements changed.", None), ("Describe a time when priorities shifted.", None), ("What happened when the scope changed on the demand forecast?", None), ("What went wrong with the neural network forecast?", None), ("How long did the neural network forecast take to build?", None), ("Did you need deep learning for your forecasts?", "deep"), ("Why BigQuery?", None), ("Why Gemini and not another model?", None),
    ("What was the toughest part of the demand forecast?", None), ("Who labeled the 1,850 questions?", None), ("Tell me about a time a stakeholder disagreed with you.", None),
    ("What exactly got the error rate down from 21% to 4.2%?", None), ("Why did you choose that approach?", None), ("What did you own?", "role"), ("Were you hands-on or just managing?", "role"),
    ("Which parts of the AI analyst did you personally write?", None), ("Why association rules instead of deep learning?", "vendor"), ("Why did you forecast shipments per order and not revenue?", "staffing"),
    ("How did you forecast staffing?", "staffing"), ("What was your AI analyst built on?", "analyst"), ("We're a 10-person company. Is this overkill for us?", "smaller"),
    ("Would you do the same for a smaller client?", "smaller"), ("What would you need from us to start?", "need"),
    ("I want to know how long the AI analyst took to build.", None), ("What would you need from our team to start?", "need"), ("Show me the small appliances analysis.", None), ("How much did the AI analyst cost to run?", None),
    ("How did you decide on BigQuery?", None), ("Did the demand forecast ever fail?", None), ("What was the hardest decision on the AI analyst?", None), ("Do you always reach for an LLM?", "turned"),
    ("How long were you in a hands-on role?", None)])
def test_without_the_model_an_answer_fits_or_is_not_given(question, topic):
    text = ask(question)[-1]["text"]
    assert text == agent.TOPICS[topic]["answer"] if topic else READY in text or text.startswith("I haven't shared ") and agent.gap(question)


@pytest.mark.parametrize("before, question, topic", [("How did you replace the outside vendor?", "Why that method?", "vendor"), ("How did you forecast staffing?", "How accurate was it?", "staffing"),
                                                     ("What tools have you worked with?", "Why that one?", None), ("How did you forecast staffing?", "Could it work for a clinic?", None),
                                                     ("How did you replace an outside vendor?", "How accurate was this demand forecast?", "accuracy"), ("What did you build for marketing?", "How accurate was it?", None)])
def test_without_the_model_a_follow_up_keeps_its_subject(before, question, topic):
    text = ask(question, history=[{"question": before, "answer": "An earlier answer."}])[-1]["text"]
    assert text == agent.TOPICS[topic]["answer"] if topic else READY in text


@pytest.mark.parametrize("question", ["How small was your team?", "How big was your team?", "How long did the AI analyst take to build?", "Why BigQuery?", "What made you choose Gemini?", "How did you decide on BigQuery?", "Who labeled the 1,850 questions?",
                                      "What exactly got the error rate down from 21% to 4.2%?", "I'm a recruiter. How big was your team?", "I have a question about how long the AI analyst took to build."])
def test_an_unpublished_detail_is_not_blamed_on_the_connection(question):
    text = ask(question)[-1]["text"]
    assert text.startswith("I haven't shared ") and "live" not in text


@pytest.mark.parametrize("question", ["Where do you start on a new project?", "How many people used the AI analyst?", "How do you compare a new model?", "How long did the AI analyst take to answer?", "How long did answers take on the AI analyst?", "Who tested the AI analyst?", "How much did the search demo cost to run?"])
def test_a_published_detail_is_never_called_unshared(question):
    assert "haven't shared" not in ask(question)[-1]["text"]


@pytest.mark.parametrize("before, question, topic", [("How did you forecast staffing?", "And the results?", "staffing"), ("How did you replace the outside vendor?", "How accurate was the model?", "vendor"), ("", "Did you build the AI analyst alone?", "role"),
                                                     ("", "How accurate was your next-purchase model?", None), ("", "Did you monitor drift in your demand forecasts?", None), ("", "How many stores did the demand forecast cover?", None)])
def test_without_the_model_the_subject_is_read_from_the_question_or_the_last_one(before, question, topic):
    text = ask(question, history=[{"question": before, "answer": "An earlier answer."}] if before else [])[-1]["text"]
    assert text == agent.TOPICS[topic]["answer"] if topic else READY in text


def test_a_recruiter_can_introduce_themselves_before_a_job_post():
    assert agent.is_job("I'm a recruiter. Senior Data Scientist. Build churn models for subscription renewals on Azure. Python and SQL required.")
    assert not agent.is_job("I have a question about how long the AI analyst took to build.")


def test_the_first_screen_offers_the_personal_agent():
    page = client.get("/").text
    order = [page.index(x) for x in ("I'm Abhishek Mishra.", '<h1 id="title">Ask my AI about my work.</h1>', 'id="box"', 'id="note"', 'id="how"', "$8.8M</dd>", "93%</dd>", "+5%</dd>", 'href="/work/"')]
    assert order == sorted(order) and page.count("<textarea") == 1 and page.count("<h1") == 1   # the phone's reading order, with the privacy line before anything can be sent
    for qualifier in ("in measured and modeled business value", "median weekly forecast accuracy", "units per order against a vendor, A/B tested"):
        assert f"<dt>{qualifier}</dt>" in page
    assert 'data-id="' not in page.split("<script")[0]   # no suggested questions before the first one
    assert "12 sec" not in page and "orb" not in page and 'class="rail"' not in page   # the 12 seconds stay with the Retail Analyst
    assert "&lt;12 sec" in client.get("/work/").text


def test_the_short_privacy_line_follows_the_settings(monkeypatch):
    monkeypatch.setenv("LOG_QUESTIONS", "1")
    page = client.get("/").text
    assert "Chats kept for 30 days · <u>Privacy</u>" in page and "We keep chats for 30 days" in page and 'href="/about-data/#chats"' in page
    assert "Saved answers · Chats kept" in page and "Saved answers from facts I approved" in page
    monkeypatch.delenv("LOG_QUESTIONS")
    page = client.get("/").text
    assert "30 days" not in page and "<!--chat" not in page and "#chats" not in page and "Saved answers · <u>" in page
    monkeypatch.setattr(llm, "available", lambda: True)
    page = client.get("/").text
    assert "Live AI answers from facts I approved" in page and "Questions go to Google" in page and "Saved answers" not in page


@pytest.mark.parametrize("names", ["Databricks and Azure", "Databricks, Azure or SAP", "AWS, and Azure", "Databricks"])
def test_dropping_what_i_do_not_use_never_leaves_a_claim_behind(monkeypatch, names):
    model(monkeypatch, {**GOOD, "facts": ["T14"], "text": f"My production work runs on Google Cloud and BigQuery, not {names}. The pipelines carry over."})
    last = ask("What would you run our pipelines on?")[-1]
    assert last["engine"] == "gemini" and last["text"] == "My production work runs on Google Cloud and BigQuery. The pipelines carry over."


def test_a_flourish_and_a_stray_remark_are_dropped(monkeypatch):
    lead = "I led data science and data engineering teams, and I did the work."
    model(monkeypatch, {**GOOD, "facts": ["L1", "L2"], "text": f"{lead} That combination allowed me to guide the design while building the AI analyst."})
    assert ask("Were you hands-on or just managing?")[-1]["text"] == lead
    habit = "I have led and mentored data scientists and data engineers through code reviews."
    model(monkeypatch, *[{**GOOD, "facts": ["A7"], "text": f"{habit} I haven't shared a specific example."}] * 2)
    assert ask("How did you keep quality up across your team?")[-1]["text"] == habit
    assert ask("How do you handle pressure from a team?")[-1]["text"].endswith("I haven't shared a specific example.")


def test_a_typed_question_is_not_offered_again(monkeypatch):
    model(monkeypatch, *[{**GOOD, "next": ["value", "accuracy", "built"]}] * 2)
    first = ask("What went into the $8.8M?")[-1]
    assert "value" not in [n["id"] for n in first["next"]]
    second = ask("How accurate were those forecasts?", history=[{"question": "What went into the $8.8M?", "answer": "An earlier answer."}])[-1]
    assert not {"value", "accuracy"} & {n["id"] for n in second["next"]}


@pytest.mark.parametrize("question, says, fact", [
    ("Did you hire and train the whole team?", "who hired or trained", "A7"), ("Who trained your analysts?", "who hired or trained", "A7"), ("Were you responsible for hiring?", "who hired or trained", "A7"),
    ("How many people did you hire?", "who hired or trained", "A7"), ("Which bits of the demand forecast did you code yourself?", "who wrote which part", "L2"), ("Did you write all the code yourself?", "who wrote which part", "L2"),
    ("How big was your team?", "how big the team was", "L1"), ("Who labeled the 1,850 questions?", "who labeled", "R6"), ("Tell me about a conflict on your team.", "a specific example", "A8"),
    ("Why Gemini and not another model?", "why I chose Gemini", "T8"), ("How long did the AI analyst take to build?", "how long it took", "R5"), ("What was the toughest part of the demand forecast?", "the toughest part", "R9")])
def test_a_gap_is_named_and_followed_by_the_nearest_fact(monkeypatch, question, says, fact):
    last = ask(question)[-1]
    assert last["text"].startswith("I haven't shared ") and says in last["text"] and last["engine"] == "rules" and [f["text"] for f in last["facts"]][0] in {agent.FACTS[fact]["text"], agent.FACTS["L1"]["text"]}
    sent = model(monkeypatch, {**GOOD, "facts": agent.gap(question)[2], "text": last["text"]})
    assert ask(question)[-1]["engine"] == "gemini" and "not published" in sent[0] and len(sent) == 1   # the same words pass every live check


@pytest.mark.parametrize("question", ["What parts of the business did you build forecasts for?", "Did you train the churn models?", "How did you train the forecasting models?", "Did you train the model on all store orders?", "Did you mentor anyone?", "Were you hands-on?",
                                      "Did you build the recommendation engine?", "Who used the AI analyst?", "How many people used the AI analyst?", "Can you train my team to use it?", "We want to hire a data scientist. Do you fit?", "Tell me about a time you threw away a model."])
def test_what_is_published_is_not_called_a_gap(question):
    assert agent.gap(question) is None and "haven't shared" not in ask(question)[-1]["text"]


@pytest.mark.parametrize("text, ids, still", [
    ("I run weekly comparisons of managed and custom models for shipment forecasting.", ["P3"], True), ("My AI analyst runs on Gemini on Vertex AI, BigQuery and FastAPI.", ["T1"], True),
    ("The forecast is used for staffing, carrier allocation and peak planning.", ["R12"], True), ("It ran weekly comparisons of managed and custom models.", ["P3"], False),
    ("I ship the simplest model that wins.", ["W2"], False), ("The marketing team uses it to test messaging.", ["R19"], False), ("My production work runs on Google Cloud.", ["T7"], False)])
def test_finished_work_stays_in_the_past_tense(text, ids, still):
    assert ("past tense" in (checked(text, *ids) or "")) is still


def test_the_vendor_result_is_not_given_to_the_next_purchase_system():
    assert checked("My next-purchase system replaced the outside vendor.", "R7", "P5")
    assert not checked("The recommendation engine replaced the outside vendor. My customer-level next-purchase recommendations ran weekly.", "R7", "P5")


@pytest.mark.parametrize("before, question, says", [("What was your AI analyst built on?", "How long did it take to build?", "how long it took. 72+"), ("What was your AI analyst built on?", "Why that model?", "why I chose Gemini"),
                                                    ("Tell me about the demand forecast.", "What was the hardest part of it?", "the toughest part was. My demand"), ("Tell me about the demand forecast.", "Did you write it yourself?", "who wrote which part")])
def test_a_gap_keeps_the_subject_of_the_conversation(before, question, says):
    assert says in ask(question, history=[{"question": before, "answer": "An earlier answer."}])[-1]["text"]


@pytest.mark.parametrize("before, question", [("Who labeled the 1,850 questions?", "And how accurate was it?"), ("How big was your team?", "What did the forecasts achieve?")])
def test_an_earlier_gap_does_not_make_the_next_question_one(before, question):
    assert agent.gap(question, [{"question": before, "answer": "An earlier answer."}]) is None


# Found by the last independent review.
@pytest.mark.parametrize("text, ids", [
    ("I helped hire and train data scientists and data engineers.", ["A7", "L1"]),
    ("I was involved in hiring data scientists and data engineers.", ["L1", "A7"]),
    ("I led the hiring of data scientists and data engineers.", ["L1", "A7"]),
    ("I trained VP and C-level stakeholders on the AI analyst.", ["A8", "R5"]),
    ("I trained store managers on the shipment forecasts.", ["R12"]),
    ("I trained a business analyst.", ["A7"]),
    ("About $7M is modeled, from recovered hotel bookings and a vendor contract.", ["R2"]),
    ("About $1.8M is measured, from my forecasts and AI analyst.", ["R2"]),
    ("About $7M is modeled: tracked online sales after identified products went live, an outside vendor's contract ended, and recovered hotel bookings.", ["R2"]),
    ("My demand forecasts are refreshed daily and reach 93% median weekly accuracy. For your supply chain, I would swap in your demand drivers.", ["R9", "I2"]),
    ("My AI analyst runs on Gemini. Try the Analyst Agent demo.", ["T1", "M4"]),
    ("My customer-level next-purchase recommendations beat the vendor by 5% in units per order in a 50/50 A/B test.", ["R7", "P5"]),
    ("My recommendation engine beat the vendor by 5% and ran weekly. I also built customer-level next-purchase recommendations.", ["R7", "P5"]),
    ("My team built the BigQuery pipelines; I focused on the Gemini prompts.", ["L1", "T1"]),
])
def test_reviewed_false_claims_are_held(text, ids):
    assert checked(text, *ids)


@pytest.mark.parametrize("text, ids", [
    ("Across my work in forecasting and recommendations, I delivered $8.8M in measured and modeled business value.", ["R1", "R9", "R7"]),
    ("I trained churn models for clients with 2M+ subscribers.", ["R17"]),
    ("About $1.8M is measured, and about $7M is modeled, from decisions teams made with my forecasts and AI analyst.", ["R2"]),
    ("The $8.8M is $1.8M measured, from tracked online sales, a vendor contract that ended and recovered hotel bookings, plus $7M modeled from decisions made with my forecasts and AI analyst.", ["R1", "R2"])])
def test_reviewed_true_statements_pass(text, ids):
    assert not checked(text, *ids)


@pytest.mark.parametrize("question", ["Did you train the AI analyst?", "Were you responsible for training the forecasting models?", "Who wrote the code for these demos?", "Did you write any Python code?", "Who coded this site?", "Why didn't you let Gemini do the math?",
                                      "Why doesn't the search demo call Gemini?", "Tell me about a time you dropped a stacked forecast.", "How big a team do you need to start?", "How long did the AI analyst take to answer?"])
def test_reviewed_answerable_questions_are_not_called_gaps(question):
    assert agent.gap(question) is None and "haven't shared" not in ask(question)[-1]["text"]


@pytest.mark.parametrize("earlier, question, topic", [(["How did you forecast staffing?", "How accurate was it?"], "And the results?", "staffing"), (["How did you replace the outside vendor?", "How accurate was it?"], "And how did you test it?", "vendor"),
                                                      (["How did you replace the outside vendor?", "And what were the results?"], "Why that approach?", "vendor")])
def test_a_third_turn_looks_past_a_question_without_a_subject(earlier, question, topic):
    assert ask(question, history=[{"question": q, "answer": "An earlier answer."} for q in earlier])[-1]["text"] == agent.TOPICS[topic]["answer"]


@pytest.mark.parametrize("question, ids, answer", [("Tell me about a time you dropped a model.", ["W2"], agent.TOPICS["hardest"]["answer"]), ("Did you write any Python code?", ["L1", "L2", "R18"], agent.CODE[0]), ("Do you code?", ["L1", "L2", "R18"], agent.CODE[0])])
def test_a_published_example_is_never_opened_with_a_gap(monkeypatch, question, ids, answer):
    assert ask(question)[-1]["text"] == answer
    sent = model(monkeypatch, {**GOOD, "facts": ids, "text": f"I haven't shared a specific example. {answer}"}, {**GOOD, "facts": ids, "text": answer})
    last = ask(question)[-1]
    assert last["text"] == answer and last["engine"] == "gemini" and len(sent) == 2 and "never say that it is not shared" in sent[0]


def test_which_parts_i_wrote_is_said_to_be_unshared(monkeypatch):
    lead = "I led data science and data engineering teams, and I did the work."
    calls = model(monkeypatch, {**GOOD, "facts": ["L1", "L2"], "text": lead}, {**GOOD, "facts": ["L1", "L2"], "text": f"I haven't shared which parts I wrote. {lead}"})
    last = ask("Which parts of the AI analyst did you personally write?")[-1]
    assert last["engine"] == "gemini" and last["text"].startswith("I haven't shared which parts I wrote.") and last["corrected"], calls


def test_a_working_habit_does_not_bring_a_project_link():
    assert ask("Would you do the same for a smaller client?")[-1]["links"] == []
    assert [x["label"] for x in ask("How accurate were your forecasts?")[-1]["links"]] == ["Demand Forecast"]


@pytest.mark.parametrize("question", ["What were the forecasts used for?", "Were the forecasts accurate?"])
def test_were_is_not_read_as_we_are(question):
    assert ask(question)[-1]["text"] == agent.TOPICS["accuracy"]["answer"]


def test_without_the_model_a_third_turn_still_knows_the_subject():
    history = [{"question": "How did you replace the outside vendor?", "answer": "An earlier answer."}, {"question": "Why that method?", "answer": "An earlier answer."}]
    assert ask("And how did you test it?", history=history)[-1]["text"] == agent.TOPICS["vendor"]["answer"]


def test_saved_answers_are_short():
    long = {t["id"]: len(t["answer"].split()) for t in agent.TOPICS.values() if len(t["answer"].split()) > 65}
    assert set(long) <= {"built", "industry", "job"} and max(long.values()) <= 90


def test_the_question_sets_keep_gaps_apart():
    from pathlib import Path
    qs = json.loads((Path(__file__).parent / "chat_eval/tuning.json").read_text(encoding="utf-8"))
    assert len(qs) == len({q["id"] for q in qs}) == 36 and {q["kind"] for q in qs} == {"answerable", "gap"}
    assert all(q["turns"] and q["want"] for q in qs) and max(len(q["turns"]) for q in qs) == 3


@pytest.mark.parametrize("reason", ["rate_limited", "daily_spend"])
def test_an_answer_after_the_daily_limit_says_when_live_ones_return(reason):
    last = agent.saved("How accurate were your forecasts?", set(), reason)
    assert last["note"] == "Cached response · Live queries reset daily" and last["facts"] and "**93%" in last["text"]
