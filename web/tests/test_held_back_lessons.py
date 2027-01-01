"""Five behaviours that the held-back questions showed were weak: design credit, public evidence, modeled value, what to verify, and invented events."""
import re

import pytest
from test_ask_me import ask, checked, fresh, model  # noqa: F401

from ask_me import agent

JOB = "We need someone to lead four engineers building demand forecasts on Azure. Give me the strongest evidence of fit and the part you'd want us to verify."
FIT = {"kind": "answer", "needs": [{"need": "forecasts", "main": True, "match": "done"}], "facts": ["R9"], "text": "- **Delivered:** my forecasts reached 93% median weekly accuracy across 10+ product categories.", "next": []}
TOTAL = [{"question": "What went into the $8.8M?", "answer": "About $1.8M is measured. About $7M is modeled."}]


# ---- design credit ----
@pytest.mark.parametrize("question", ["For the retail analyst in particular, which design decisions can I credit to you alone?", "Did you design the AI analyst yourself?", "Were you the sole architect of the recommendation engine?",
                                      "Who designed the forecast pipeline?", "Whose idea was the vendor A/B test?", "Can I say you single-handedly designed the analyst?", "Is it fair to credit you with the architecture decisions?", "What did you personally design?"])
def test_sole_design_credit_is_an_open_gap_beside_the_approved_role(question):
    text = ask(question)[-1]["text"]
    assert "haven't shared which design decisions were mine alone" in text and "I led data science and data engineering teams, and I did the work" in text


@pytest.mark.parametrize("claim", ["I designed the structure where Gemini picked the look-ups and code did the arithmetic.", "I architected the AI analyst.", "The design was mine.", "I came up with the analyst's governed metric definitions.",
                                   "I made the architecture decisions for the AI analyst.", "I was the lead architect of the AI analyst.", "The AI analyst was designed by me."])
def test_describing_the_design_never_becomes_a_claim_to_it(claim):
    assert checked(claim, "T1", "L1", "L2")


@pytest.mark.parametrize(("text", "ids"), [("In the AI analyst, the model picked the look-ups, code did the arithmetic, and checks traced every number.", ["T1"]), ("I built an AI analyst that 72+ people used.", ["R5"]),
                                           ("I led data science and data engineering teams, and I did the work.", ["L1", "L2"]), ("I would design the same checks for your data.", ["T1"]), ("I changed the forecast target from revenue to shipments per order.", ["R13"])])
def test_supported_descriptions_of_my_work_still_pass(text, ids):
    assert not checked(text, *ids)


# ---- public evidence: see test_public_evidence.py ----
def test_a_production_figure_is_never_a_demo_result():
    assert checked("The Analyst Agent demo cut its error rate from 21% to 4.2%.", "R6", "M4")
    assert not checked("No. The 4.2% error rate is from production, and the demo was right on 47 of 60 tries (78%) on unseen questions.", "R6", "M4")


# ---- modeled value ----
@pytest.mark.parametrize(("question", "history"), [("Could I describe the rest on a slide as revenue the business collected?", TOTAL), ("So is that real revenue?", TOTAL), ("Is the $7M actual revenue?", []), ("Can we say the business collected $8.8M?", []),
                                                   ("Was the $8.8M profit?", []), ("So the modeled part is cash in the bank?", [])])
def test_modeled_value_as_revenue_gets_a_plain_no(monkeypatch, question, history):
    assert ask(question, history=history)[-1]["text"].startswith("No. About $7M of the $8.8M is modeled")
    vague = {"kind": "answer", "facts": ["R1", "R2"], "text": "About $7M of the $8.8M is modeled, from decisions teams made with my forecasts and AI analyst.", "next": []}
    model(monkeypatch, vague, vague | {"text": "No. " + vague["text"]})
    assert ask(question, history=history)[-1]["text"].startswith("No.")


def test_the_total_is_never_called_revenue():
    assert checked("My work brought in $8.8M in revenue.", "R1", "R2") and checked("The $7M is profit from my forecasts and AI analyst.", "R2")
    assert not checked(agent.MODELED[0], *agent.MODELED[1])


# ---- what to verify ----
def test_a_fit_check_names_the_gap_it_was_asked_about(monkeypatch):
    for live in (False, True):
        if live:
            model(monkeypatch, FIT)
        last = ask(JOB)[-1]
        assert "**To verify:** Ask me to show how I would build a small demand forecast on Azure" in last["text"] and "Google Cloud and BigQuery" in last["text"] and "not Azure" in last["text"] and "how many people I led" in last["text"]


@pytest.mark.parametrize(("question", "named"), [("What should I verify before hiring you for a Databricks role?", "Databricks"), ("Where are the gaps for an Azure forecasting lead?", "Azure"), ("What is the biggest risk in hiring you for a healthcare role?", "healthcare"),
                                                 ("Which of our needs would you not match for a Kubernetes-heavy role?", "Kubernetes")])
def test_gaps_are_named_outside_a_job_post_too(question, named):
    text = ask(question)[-1]["text"]
    assert named in text and re.search(r"\b[Aa]sk me to (?:show|walk)", text) and "What carries over: " in text
    assert text.startswith("My production work" if re.search("gaps|risk|not match", question) else "Ask me to")


def test_a_follow_up_uses_the_post_before_it():
    assert "Azure" in ask("What should we verify?", history=[{"question": JOB, "answer": "x"}])[-1]["text"]


def test_how_to_close_a_gap_is_not_answered_with_the_list_again():
    assert not agent.to_verify("How would you close that gap?", [{"question": JOB, "answer": "x"}])


@pytest.mark.parametrize("question", ["Are you still running that comparison every week today?", "Is the AI analyst still in use?", "Does it still run?"])
def test_whether_it_still_runs_is_an_open_gap(question):
    assert ask(question)[-1]["text"] == "I haven't shared whether it still runs today."


def test_a_post_that_does_not_ask_is_not_given_a_list_of_gaps(monkeypatch):
    model(monkeypatch, FIT)
    assert "To verify" not in ask("We need someone to lead four engineers building demand forecasts on Azure, with Python and SQL skills.")[-1]["text"]


# ---- small gaps from the later sets ----
@pytest.mark.parametrize(("question", "has"), [("did he speak about any of those projects at NeurIPS 2025 or get a patent out of the telecom work?", "I haven't shared any talks, papers or patents."), ("Which part of your analyst's improvement can you confidently attribute to one particular change?", "I haven't shared what caused the drop."),
                                               ("do you have the signed CFO audit memo or exact line-item breakdown for that $8.8M?", "No audit or line-by-line breakdown"), ("So should I list production Azure experience as confirmed on the interview sheet?", "My production work is on Google Cloud and BigQuery, not Azure.")])
def test_these_open_with_the_direct_answer(question, has):
    assert ask(question)[-1]["text"].startswith(has)


# ---- events nobody reported ----
@pytest.mark.parametrize("question", ["Did you ever get forecast funding approved on the strength of a single demo? I\u2019m looking for a real example for an interview.", "Who approved the budget for the AI analyst?", "Did leadership fund the forecasts after a demo?",
                                      "Tell me a story about winning executive buy-in.", "Did your work win any awards?"])
def test_an_event_that_is_not_published_is_an_open_gap(question):
    assert ask(question)[-1]["text"].startswith("I haven't shared an example of that.")


@pytest.mark.parametrize("claim", ["Leadership funded the forecasts after one demo.", "The forecasts were funded after a single demo.", "Executives approved the budget once they saw the demo.", "The board signed off on the AI analyst.", "The company expanded the program to every division.",
                                   "I won over the finance team with one demo.", "After the pilot, leadership asked for a second version.", "Stakeholders praised the forecasts.", "My demo got executive buy-in."])
def test_an_invented_event_is_held_whoever_it_is_about(claim):
    assert checked(claim, "R9", "A8", "R10")


@pytest.mark.parametrize("claim", ["While that work ran on full inventory data, a sales-only model would still let you plan.", "Those forecasts relied on weather data.", "My models were trained on five years of receipts."])
def test_what_past_work_ran_on_needs_a_fact(claim):
    assert checked(claim, "R9", "R10", "W6")


def test_what_past_work_ran_on_passes_when_a_fact_says_it():
    assert not checked("It ran on a cloud data warehouse, and the AI analyst used Gemini on Vertex AI.", "P1", "T1") and not checked("That work ran on Google Cloud.", "T7")


@pytest.mark.parametrize(("text", "ids"), [("Business teams published them, and my analysis found the products.", ["R8"]), ("Merchandisers reviewed audit findings before changes went out.", ["P6"]), ("Teams used my forecasts in merchandising, finance and buying.", ["R10"]),
                                           ("Merchants, planners and engineers acted on the output.", ["R4"]), ("My leadership included code reviews, sprint planning and checks before executive demos.", ["A7"])])
def test_reported_events_still_pass(text, ids):
    assert not checked(text, *ids)


@pytest.mark.parametrize("question", ["How did you design the A/B test?", "What would you design for us?", "How do you get executive buy-in?", "Who approved the facts in this chat?", "Did your forecasts help revenue planning?", "How much was actually measured?", "Which demo should I open first?",
                                      "How do you test a model?", "What risks do you see with LLMs?", "How do you handle missing data?", "Are you a good fit for a retail role?", "Did you build the analyst?", "How do you verify the numbers?", "We run a hospital. What would you build first?"])
def test_ordinary_questions_are_not_caught(question):
    assert not agent.gap(question) and not agent.known(question) and not agent.to_verify(question)
