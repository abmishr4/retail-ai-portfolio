"""A demo's published result is never mixed up with a production one, and what we point a visitor to is really on the page."""
import re

import pytest
from test_ask_me import ALL, GOOD, ask, client, fresh, model, pick  # noqa: F401

from ask_me import agent, evidence
from ask_me.checks import problem, unbacked

DEMO = [{"question": "How was the public analyst tested?", "answer": evidence.ANALYST[0]}]
WORK = [{"question": "How accurate was your AI analyst?", "answer": "I tested it on 1,850 labeled questions and cut its error rate from 21% to 4.2%."}]
FORECAST = [{"question": "How accurate were your forecasts?", "answer": "93% median weekly forecast accuracy across 10+ product categories."}]
TOTAL = [{"question": "What went into the $8.8M?", "answer": "About $1.8M is measured and about $7M is modeled."}]


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize(("question", "history"), [
    ("I have five minutes to inspect the public analyst. Where would I look for evidence that its answers were tested?", []), ("What result can I verify in that public evaluation?", WORK), ("Where on this site can I check your evaluation?", []),
    ("How well does the demo analyst score?", []), ("Is there public evidence of your model's accuracy?", []), ("Where can I check that?", DEMO), ("Is there a link for that?", DEMO), ("Where would I find the published test result for the analyst?", []),
    ("Can I see how the analyst was tested?", []), ("We run a hospital. Where can I see that your demo was tested?", [])])
def test_someone_who_wants_to_look_is_sent_to_the_published_result(monkeypatch, live, question, history):
    if live:
        model(monkeypatch)   # no reply is queued: these never reach the model
    last = ask(question, history=history)[-1]
    assert "47 of 60" in last["text"] and "The calls I made" in last["text"] and "invented data" in last["text"] and not re.search(r"1,850|4\.2%|21%", last["text"])
    assert last["links"][0]["href"] == "/work/#decisions"


def test_the_page_we_point_to_shows_that_result():
    page = client.get("/work/").text
    section = page.split('<section id="decisions">')[1].split("</section>")[0]
    assert "The calls I made" in section and "47 of 60" in section and "78%" in section


@pytest.mark.parametrize(("question", "history", "no"), [("Is the 78% on the demo the same as your 4.2% error rate?", [], True), ("Could I cite that as the score for the system people used at work?", DEMO, True), ("How does the demo's score compare with the production result?", [], False),
                                                         ("What's the difference between the 47 of 60 and the 4.2%?", [], False), ("And at work?", DEMO, False)])
def test_a_comparison_labels_both_results(question, history, no):
    text = ask(question, history=history)[-1]["text"]
    assert re.search(r"public demo was right on 47 of 60", text) and re.search(r"In production, .*21% to 4\.2% on 1,850", text) and text.startswith("No, they are two separate tests.") is no


@pytest.mark.parametrize(("question", "history"), [("Where can I check that?", WORK), ("Can I see it?", WORK), ("Is that public?", WORK), ("Can I verify the 4.2% error rate here?", [])])
def test_a_production_figure_is_said_to_be_private_first(question, history):
    text = ask(question, history=history)[-1]["text"]
    assert text.startswith("That test was of the production system and is not public") and "demo's own result, 47 of 60" in text


def test_the_same_question_about_other_figures_stays_honest():
    a, b = (ask("Where can I check that?", history=h)[-1]["text"] for h in (FORECAST, TOTAL))
    assert "is from production, and its test is not public" in a and "Demand Forecast" in a and "not public" in b and "47 of 60" not in a + b


@pytest.mark.parametrize(("question", "history"), [
    ("How did you test the analyst?", []), ("How was the production analyst tested?", []), ("What was the production error rate?", []), ("How accurate were your forecasts?", []), ("Can I see the code?", []), ("Which demo should I open first?", []), ("Can you check our forecast accuracy?", []),
    ("What caused it?", WORK), ("How long did that take?", WORK), ("What did teams use them for?", FORECAST), ("Where did you compare your work against an outside vendor, and what improved?", []), ("How do you test a model?", []), ("Can you show me an example?", WORK),
    ("Which result on your portfolio came from an A/B comparison, and what was the comparison point?", [])])
def test_other_questions_are_left_alone(question, history):
    assert evidence.answer(question, history) is None


def test_a_live_answer_that_offers_a_production_figure_as_public_is_sent_back(monkeypatch):
    bad = {"kind": "answer", "facts": ["R6"], "text": "I tested the AI analyst on 1,850 labeled questions and cut its error rate from 21% to 4.2%.", "next": []}
    good = {"kind": "answer", "facts": ["M4"], "text": "The Analyst Agent demo was right on 47 of 60 tries (78%) on unseen questions.", "next": []}
    sent = model(monkeypatch, bad, good)
    assert ask("Where can I see that the demo was tested? And why Gemini?")[-1]["text"] == good["text"] and len(sent) == 2


@pytest.mark.parametrize("ready", [evidence.ANALYST, evidence.BOTH, evidence.PRIVATE, *[(t, i) for _, t, i in evidence.DEMOS.values()]], ids=lambda r: r[0][:30])
def test_ready_texts_hold_against_the_facts(ready):
    assert problem(ready[0], pick(*ready[1]), ALL) is None and unbacked(ready[0], pick(*ready[1])) is None


# ---- a concrete interview check ----
@pytest.mark.parametrize(("question", "task"), [("Our team uses Azure and needs a forecasting lead. Which part of your background maps directly, and what should we ask you to demonstrate?", "a small demand forecast on Azure"),
                                                ("What should we ask you to prove in an interview for a Snowflake analytics role?", "a small reporting pipeline on Snowflake"), ("What should we verify for a chatbot role on AWS?", "a small assistant whose numbers are checked by code on AWS")])
def test_what_to_verify_is_something_to_ask_for(question, task):
    text = ask(question)[-1]["text"]
    assert text.startswith("**Closest match:**") and f"build and walk through {task}" in text and "My production work is on Google Cloud and BigQuery" in text


# ---- what a pasted role gets ----
@pytest.mark.parametrize("question", ["Before I paste a position description, tell me what feedback I can get and what happens to the words I enter.", "What do I get back if I paste a job ad, and is it saved?",
                                      "If I paste a role description here, what can this chat tell me about your fit, and what happens to the text I submit?"])
def test_feedback_and_privacy_are_both_answered(monkeypatch, question):
    monkeypatch.setenv("LOG_QUESTIONS", "1")
    off = ask(question)[-1]["text"]
    assert "closest to the role" in off and "live AI, which is off right now" in off and "30 days" in off and "Gemini" not in off
    model(monkeypatch)
    on = ask(question)[-1]["text"]
    assert "compare the role's main needs" in on and on.endswith("Please leave out personal information.") and "Google Gemini" in on


@pytest.mark.parametrize("question", ["What would you put in a job description for a data scientist?", "How did teams use the role of data?", "What was your role?", "Can you tell me how you help with a role like ours?"])
def test_feedback_is_only_for_someone_about_to_paste_a_role(question):
    assert agent.feedback(question) is None
