"""What the chat says about the visitor's own text: always the site's notice, in every mode, and never the model's guess."""
import pytest
from test_ask_me import GOOD, ask, fresh, model  # noqa: F401

from ask_me import agent, handling
from retail_core import llm, questions

JOB = ("Senior data scientist. You will build demand forecasts for 200 warehouses with SQL and Python, keep customer data private, follow GDPR, "
       "and present results to leadership. Requirements: forecasting, GDPR knowledge and stakeholder management.")
DIRECT = ["What happens to the text I submit?", "What happens to my data?", "Is this chat private?", "Do you save my messages?", "How long do you keep this conversation?",
          "Does Google see what I type?", "Who can read this chat?", "Do you have a privacy policy?", "Before I paste our job description, is it stored anywhere?",
          "I'm a recruiter. Is this recorded?", "Will you share my job description with anyone?", "Can I delete this chat?", "Is what I paste here used to train a model?",
          "Is it safe to paste a confidential job spec here?", "Are you logging this?", "Where does the text I paste go?", "Do you keep chats?",
          "Do you read my messages?", "Does this site track me?", "Is my text sent to Google?", "I want to know if this chat is recorded."]
MIXED = ["Assess this role and tell me what happens to the text I paste.", "How accurate were your forecasts, and do you store my questions?", "What have you built? And is this chat saved?",
         "If I paste a role description here, what can this chat tell me about your fit, and what happens to the text I submit?", JOB + " Also, what happens to the text I paste?"]
WORK = ["How did you store sales data?", "How would you keep our customer data private?", "Did you share the results with leadership?", "How do you keep a model from getting worse?",
        "Did you train the model on all orders?", "We need to process patient records securely. Can you help?", "How does this chat work?", "Is the 78% on the demo the same as your 4.2% error rate?",
        "Can I see the code?", "Did the store teams see the forecasts?", "What proof can I look at on this site that you test your models?",
        "Can you read this job post and tell me if you are a fit?", "Can I see your test results on this site?", "Can you answer this question: how did you keep forecasts fresh?", "Did you keep the site simple?",
        "Is the code of this site public?", "Does this role suit someone who keeps data private?", "Role: engineer. You will store the text and images in a warehouse.", "How do you process the text in a search?", JOB]


@pytest.fixture(autouse=True)
def keeping(monkeypatch):
    monkeypatch.setenv("LOG_QUESTIONS", "1")


@pytest.mark.parametrize("question", DIRECT)
def test_a_question_about_their_text_gets_the_site_notice_without_a_model_call(monkeypatch, question):
    sent = model(monkeypatch)
    last = ask(question)[-1]
    assert last["text"] == questions.notice(True) and "30 days" in last["text"] and "Gemini" in last["text"]
    assert last["links"][0]["href"] == "/about-data/#chats" and not sent


@pytest.mark.parametrize("question", DIRECT)
def test_saved_mode_says_how_long_and_leaves_gemini_out(question):
    assert ask(question)[-1]["text"] == questions.notice(False)


@pytest.mark.parametrize("question", MIXED)
def test_a_mixed_request_gets_both_parts(monkeypatch, question):
    sent = model(monkeypatch, GOOD)
    text = ask(question)[-1]["text"]
    assert text.startswith(GOOD["text"]) and text.endswith(questions.notice(True))
    assert "what happens to" not in sent[0].split("QUESTION")[-1].lower()


def test_a_mixed_request_gets_both_parts_in_saved_mode():
    text = ask(MIXED[1])[-1]["text"]
    assert "accuracy" in text and text.endswith(questions.notice(False)) and "Gemini" not in text


@pytest.mark.parametrize("question", WORK)
def test_work_questions_and_job_posts_are_left_alone(question):
    assert handling.split(question, [], agent.is_job) == (False, question)


@pytest.mark.parametrize(("before", "question", "theirs"), [
    (DIRECT[0], "For how long?", True), (DIRECT[0], "And does Gemini see it?", True), (DIRECT[0], "Who can read it?", True), (DIRECT[0], "Why?", True), (JOB, "Is it stored?", True),
    (JOB, "Do you keep that?", True), (DIRECT[0], "How accurate were your forecasts?", False), (DIRECT[0], "How long have you done this?", False), (DIRECT[0], "Is it accurate?", False),
    (JOB, "Do you keep models updated?", False), ("Tell me about the forecast.", "Why?", False)])
def test_follow_ups(before, question, theirs):
    assert handling.split(question, [{"question": before, "answer": "x"}], agent.is_job)[0] is theirs


@pytest.mark.parametrize("claim", ["Your text stays in this chat and is not saved or shared anywhere.", "The text you submit is processed only to generate this assessment and is not stored.",
                                   "This chat is private.", "Nothing you paste is saved.", "We do not store your messages."])
def test_a_guess_from_the_model_is_replaced_by_the_notice(monkeypatch, claim):
    model(monkeypatch, GOOD | {"text": f"{GOOD['text']} {claim}"})
    text = ask("How good were your forecasts?")[-1]["text"]
    assert claim not in text and text.startswith(GOOD["text"]) and text.endswith(questions.notice(True))


@pytest.mark.parametrize(("keeps", "gemini", "words"), [("1", True, ["30 days", "Gemini"]), ("1", False, ["30 days"]), ("", True, ["does not keep chats", "Google"]), ("", False, ["does not keep chats", "not sent to an AI model"])])
def test_the_reply_follows_the_settings(monkeypatch, keeps, gemini, words):
    monkeypatch.setenv("LOG_QUESTIONS", keeps)
    monkeypatch.setattr(llm, "available", lambda: gemini)
    assert all(w in handling.reply() for w in words) and ("30 days" in handling.reply()) is bool(keeps) and ("Google" in handling.reply()) is gemini


def test_published_answers_and_facts_never_look_like_a_guess():
    assert not [x["id"] for x in agent.TOPICS.values() if handling.honest(x["answer"])[1]] and not [x["id"] for x in agent.FACTS.values() if handling.honest(x["text"])[1]]
