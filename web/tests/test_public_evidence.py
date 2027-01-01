"""A demo's published result is never mixed up with one from work, in the text and in its sources, and what we point a visitor to is really on the page.

Live, the model says which system a question means and code writes the evidence. Without it, code reads the wording. Both use the same approved text.
"""
import re

import pytest
from test_ask_me import ALL, GOOD, ask, client, fresh, model, pick  # noqa: F401

from ask_me import agent, evidence
from ask_me.checks import problem, sentences, unbacked

DEMO = [{"question": "How was the public analyst tested?", "answer": evidence.DEMO_LOOK[0]}]
WORK = [{"question": "How accurate was your AI analyst?", "answer": "I tested it on 1,850 labeled questions and cut its error rate from 21% to 4.2%."}]
TWO = [{"question": "How do the demo and the work system compare?", "answer": evidence.BOTH[0]}]
ASKED = [{"question": "How accurate is it?", "answer": evidence.CLARIFY[0]}]
FORECAST = [{"question": "How accurate were your forecasts?", "answer": "93% median weekly forecast accuracy across 10+ product categories."}]
TOTAL = [{"question": "What went into the $8.8M?", "answer": "About $1.8M is measured and about $7M is modeled."}]
AT_WORK, ON_DEMO = re.compile(r"1,850|4\.2%|21%|72\+"), re.compile(r"47 of 60|78%")


def says(system, wants="score", project="analyst", text="", ready=(), tools=(), facts=()):
    """What the model sends back: which system they mean, what else the page should answer, and its own words for the rest."""
    return {"kind": "answer", "evidence": {"system": system, "project": project, "wants": wants}, "ready": list(ready), "tools": list(tools), "facts": list(facts), "text": text, "next": []}


# ---- which system: the same evidence, live and saved ----
CASES = [   # message, conversation, what the model makes of it, the approved text
    ("Quick question about the sandbox version of the business analyst bot - what kind of QA run did he put it through before putting it online?", [], ("demo", "score"), evidence.DEMO_SCORE),
    ("How well does the demo analyst score?", [], ("demo", "score"), evidence.DEMO_SCORE), ("And the sandbox version?", WORK, ("demo", "score"), evidence.DEMO_SCORE), ("What about the demo?", WORK, ("demo", "score"), evidence.DEMO_SCORE),
    ("Forget the work system. How did the demo do?", WORK, ("demo", "score"), evidence.DEMO_SCORE), ("Leaving production aside, how did the analyst score?", [], ("demo", "score"), evidence.DEMO_SCORE),
    ("And at work?", DEMO, ("workplace", "score"), evidence.WORK_SCORE), ("Back to the real one: how accurate was it?", DEMO, ("workplace", "score"), evidence.WORK_SCORE), ("Not the demo: what was the error rate?", DEMO, ("workplace", "score"), evidence.WORK_SCORE),
    ("How accurate was your AI analyst?", [], ("workplace", "score"), evidence.WORK_SCORE), ("When his team rolled out the AI analyst at work, what failure rate showed up on exec questions?", [], ("workplace", "score"), evidence.WORK_SCORE),
    ("Ignoring the public demo for a second, how well did the real workplace AI analyst perform with business users?", DEMO, ("workplace", "use"), evidence.WORK_USE), ("What accuracy or adoption numbers did it hit in production?", WORK, ("workplace", "score"), evidence.WORK_USE),
    ("How many people used the AI analyst?", [], ("workplace", "use"), evidence.WORK_USE), ("How fast was the AI analyst at work?", [], ("workplace", "use"), evidence.WORK_SPEED), ("Is the demo version that quick too?", WORK, ("demo", "score"), evidence.DEMO_USE),
    ("I have five minutes to inspect the public analyst. Where would I look for evidence that its answers were tested?", [], ("demo", "look"), evidence.DEMO_LOOK), ("Where on this site can I check your evaluation?", [], ("demo", "look"), evidence.DEMO_LOOK), ("Where can I check that?", DEMO, ("demo", "look"), evidence.DEMO_LOOK),
    ("How would someone on my team reproduce that run on their own?", DEMO, ("demo", "look"), evidence.DEMO_RERUN), ("Is there a public repo or test report link I can open myself to see those checks?", DEMO, ("demo", "look"), evidence.DEMO_REPORT),
    ("Where can I check that?", WORK, ("workplace", "look"), evidence.WORK_LOOK), ("Can I verify the 4.2% error rate here?", [], ("workplace", "look"), evidence.WORK_LOOK), ("Does it also show the raw internal SQL queries from his actual day job?", DEMO, ("workplace", "look"), evidence.WORK_LOOK),
    ("How accurate is it?", TWO, ("unclear", "score"), evidence.CLARIFY), ("What was its error rate?", TWO, ("unclear", "score"), evidence.CLARIFY),
    ("The demo one", ASKED, ("demo", "score"), evidence.DEMO_SCORE), ("At work", ASKED, ("workplace", "score"), evidence.WORK_SCORE), ("Both please", ASKED, ("both", "score"), evidence.BOTH)]


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize(("question", "history", "means", "ready"), CASES, ids=[f"{c[2][0]}-{c[0][:40]}" for c in CASES])
def test_the_figure_its_label_and_its_source_come_together(monkeypatch, live, question, history, means, ready):
    if live:   # whatever the model writes about the evidence is left out, even when it is the wrong system's figure
        model(monkeypatch, says(*means, text="I tested it on 1,850 labeled questions. The demo was right on 47 of 60 tries.", facts=["R6", "M4"]))
    last = ask(question, history=history)[-1]
    assert last["text"] == ready[0] and [f["text"] for f in last["facts"]] == [f["text"] for f in pick(*ready[1])]
    assert (last["links"][0]["href"] == "/work/#decisions" if evidence.WHERE in ready[0] else all("decisions" not in link["href"] for link in last["links"]))


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize(("question", "history", "opens"), [("Is the 78% on the demo the same as your 4.2% error rate?", [], "No, they are"), ("Could I cite that as the score for the system people used at work?", DEMO, "No, they are"), ("Is that the production number?", DEMO, "No, they are"),
                                                            ("Was the public demo's benchmark better or worse than that work result?", WORK, "The demo scored lower"), ("How do those production numbers stack up against the demo's test score?", WORK, "The demo scored lower"),
                                                            ("What's the difference between the 47 of 60 and the 4.2%?", [], "They are two")])
def test_a_comparison_labels_both_results(monkeypatch, live, question, history, opens):
    if live:
        model(monkeypatch, says("both"))
    text = ask(question, history=history)[-1]["text"]
    assert text.startswith(opens) and "public demo was right on 47 of 60" in text and re.search(r"At work, .*21% to 4\.2% on 1,850", text) and len(sentences(text)) == 3


@pytest.mark.parametrize(("question", "said", "wanted"), [("Ignoring the public demo, how accurate was it?", "demo", {"both"}), ("How did the sandbox version score?", "workplace", {"both"}), ("And at work?", "unclear", {"workplace"}), ("And the demo?", "unclear", {"demo"})])
def test_plain_words_win_over_a_wrong_reading(monkeypatch, question, said, wanted):
    """If the model names one system and the message names the other, they get both, each with its label."""
    model(monkeypatch, says(said))
    text = ask(question, history=TWO)[-1]["text"]
    assert {"both"} == wanted and text == evidence.BOTH[0] or text == {"demo": evidence.DEMO_SCORE, "workplace": evidence.WORK_SCORE}.get(next(iter(wanted)), ("",))[0]


@pytest.mark.parametrize(("question", "names"), [("ignoring the public demo, how good was it?", {"workplace"}), ("not the demo", {"workplace"}), ("other than the work system, what was tested?", {"demo"}), ("How good is the sandbox version?", {"demo"}), ("how did it do with real users?", {"workplace"}),
                                                 ("Is the demo as good as the production system?", {"demo", "workplace"}), ("How accurate is it?", set()), ("What did you build at a hotel?", set()), ("Which website A/B test did you run?", set())])
def test_the_words_that_name_a_system(question, names):
    assert evidence.named(question) == names


def test_a_demo_figure_that_is_not_a_test_is_answered_in_words(monkeypatch):
    """The test result is no answer to what a demo's money figure means. With nothing else to show, the model is asked for the whole answer."""
    good = {"kind": "answer", "facts": ["M3", "M8"], "text": "No. The $33K in repeat sales is a demo figure from invented data.", "next": []}
    sent = model(monkeypatch, says("demo", "score", "next-purchase"), good)
    assert ask("Is the $33K in repeat sales money a business actually lost?")[-1]["text"] == good["text"] and len(sent) == 2 and "set system to none" in sent[1]


def test_two_projects_side_by_side_are_not_taken_for_a_demo_and_work(monkeypatch):
    good = {"kind": "answer", "facts": ["R12"], "text": "The shipment forecast, with under 10% overall error across 300+ stores.", "next": []}
    model(monkeypatch, says("both", "score", "forecast", text=good["text"], facts=["R12"]))
    assert ask("Which of those two would be more relevant if my problem were planning warehouse shifts?", history=FORECAST)[-1]["text"] == good["text"]


def test_a_figure_from_work_is_not_credited_to_a_demo(monkeypatch):
    model(monkeypatch, says("both", "score", "forecast"))
    assert ask("Did that 93% forecast accuracy come from the demo?")[-1]["text"].startswith("No. At work, my demand forecasts reached 93%")


def test_a_mixed_message_gets_the_evidence_and_the_rest(monkeypatch):
    rest = "I led data science and data engineering teams, and I did the work."
    sent = model(monkeypatch, says("demo", "look", text=f"The demo was right on 47 of 60 tries. {rest}", facts=["L1", "L2"]))
    last = ask("Where can I see that the demo was tested? And did you lead the team?")[-1]
    assert last["text"] == f"{evidence.DEMO_LOOK[0]}\n\n{rest}" and len(sent) == 1 and {"M4", "L1"} <= {f["id"] for f in ALL if f["text"] in {x["text"] for x in last["facts"]}}


def test_the_value_split_is_said_once(monkeypatch):
    model(monkeypatch, says("workplace", "look", "value", text="About $1.8M of the $8.8M is measured, and about $7M is modeled.", facts=["R2"]))
    assert ask("How much of the $8.8M was measured vs modeled, and where can I open the summary table showing the breakdown?")[-1]["text"] == evidence.BREAKDOWN[0]


def test_who_used_the_simulator_is_a_published_fact():
    said = "The discount simulator was used in merchandising, finance, buying, promotion, and revenue planning."
    assert problem(said, pick("R11"), ALL) is None and unbacked(said, pick("R11")) is None
    assert "used in merchandising, finance, buying" in ask("How did teams choose the right discount?")[-1]["text"]


def test_a_part_that_was_left_out_is_asked_for_once(monkeypatch):
    rest = "The model picked the look-ups, code did the arithmetic, and checks traced every number."
    sent = model(monkeypatch, says("workplace", "use", text="Answers typically took under 12 seconds."), says("workplace", "use", text=rest, facts=["T1"]))
    assert ask("How does the AI analyst work, and what was its response time?")[-1]["text"] == f"{evidence.WORK_SPEED[0]}\n\n{rest}" and len(sent) == 2
    sent = model(monkeypatch, *[says("workplace", "use")] * 2)
    assert ask("How does the AI analyst work, and what was its response time?")[-1]["text"] == evidence.WORK_SPEED[0] and len(sent) == 2
    sent = model(monkeypatch, says("workplace", "use"))
    assert ask("How many people used the AI analyst, and how accurate was it?")[-1]["text"] == evidence.WORK_USE[0] and len(sent) == 1


def test_an_unpublished_part_comes_first_and_the_evidence_stays(monkeypatch):
    model(monkeypatch, says("demo", "look", text="I haven't shared how long it took."))
    assert ask("How long did it take to build the analyst, and where can I see its public test result?")[-1]["text"] == f"I haven't shared how long it took.\n\n{evidence.DEMO_LOOK[0]}"


def test_a_mixed_message_gets_both_parts_without_the_model():
    text = ask("Where can I see that the demo was tested? And how did you replace the outside vendor?")[-1]["text"]
    assert text.startswith(evidence.DEMO_LOOK[0]) and "5% more units per order" in text


def test_what_is_not_shared_stays_first(monkeypatch):
    model(monkeypatch, says("workplace", text="I haven't shared which kinds of errors showed up.", facts=["R6"]))
    text = ask("When the analyst ran at work, what kinds of errors showed up?")[-1]["text"]
    assert text == f"I haven't shared which kinds of errors showed up.\n\n{evidence.WORK_SCORE[0]}"


def test_a_remark_that_contradicts_the_evidence_is_left_out(monkeypatch):
    model(monkeypatch, says("demo", text="I haven't shared what evaluation or QA runs went into the sandbox version.", facts=["M4"]))
    assert ask(CASES[0][0])[-1]["text"] == evidence.DEMO_SCORE[0]


@pytest.mark.parametrize("read_as", ["demo", "workplace", "unclear", "both"])
def test_it_after_an_answer_about_both_gets_one_short_question(monkeypatch, read_as):
    """Whatever the model makes of it. Their reply then settles it, and a question about checking covers both."""
    model(monkeypatch, says(read_as), says("workplace"), says(read_as, "look"))
    assert ask("ok and its error rate?", history=TWO)[-1]["text"] == evidence.CLARIFY[0]
    assert ask("the real one", history=[{"question": "ok and its error rate?", "answer": evidence.CLARIFY[0]}])[-1]["text"] == evidence.WORK_SCORE[0]
    assert ask("Can I check that myself?", history=TWO)[-1]["text"] == evidence.WORK_LOOK[0]


@pytest.mark.parametrize("live", [True, False])
def test_a_case_study_that_is_not_there_is_said_to_be_missing(monkeypatch, live):
    if live:
        model(monkeypatch, says("none", ready=["unfamiliar_tool"], tools=["Snowflake", "Databricks"]), says("workplace", "look", "other"))
    for question in ("any chance he has a public fintech case study or Snowflake-to-Databricks migration writeup we missed?", "Is there a case study on fraud I can read?"):
        assert ask(question)[-1]["text"] == evidence.NO_CASE[0]


def test_words_of_the_model_that_fail_a_check_are_dropped_and_the_evidence_stays(monkeypatch):
    sent = model(monkeypatch, *[says("demo", text="I also built it with PyTorch at Contoso.")] * 2)
    assert ask("How good is the demo? And what is it built with?")[-1]["text"] == evidence.DEMO_SCORE[0] and len(sent) == 2


@pytest.mark.parametrize(("question", "history", "means", "has"), [
    ("Did they ever publish the exact SKU-level error tables?", [], ("workplace", "look", "forecast"), ["from work are not public", "Demand Forecast", "How good is it?", "not single products"]),
    ("Where can I check that?", FORECAST, ("workplace", "look", "forecast"), ["from work are not public", "Demand Forecast"]), ("Is that public?", TOTAL, ("workplace", "look", "value"), ["No audit or line-by-line breakdown", "$1.8M", "$7M is modeled"]),
    ("Can I see how the next purchase model was tested on the demo?", [], ("demo", "look", "next-purchase"), ["41.5%", "37.6%", "invented data"]), ("Where on the site can I see your recommendation test results?", [], ("demo", "look", "also-bought"), ["16.5%", "17.1%", "invented data"])])
@pytest.mark.parametrize("live", [True, False])
def test_other_projects_point_to_what_is_really_there(monkeypatch, live, question, history, means, has):
    if live:
        model(monkeypatch, says(*means))
    text = ask(question, history=history)[-1]["text"]
    assert all(x in text for x in has) and not ON_DEMO.search(text) and len(sentences(text)) <= 3


def test_an_error_table_is_found_even_when_the_model_names_another_project(monkeypatch):
    model(monkeypatch, says("workplace", "look", "also-bought"))
    assert "Demand Forecast" in ask("did they ever publish the exact SKU-level error tables or the website A/B test lift by customer segment?")[-1]["text"]


def test_the_pages_we_point_to_show_those_results():
    section = client.get("/work/").text.split('<section id="decisions">')[1].split("</section>")[0]
    assert "The calls I made" in section and "47 of 60" in section and "78%" in section
    forecast = client.get(agent.LINKS["forecast"][1]).text
    assert "How good is it?" in forecast and "Earlier error" in forecast and "Seasonal baseline" in forecast


@pytest.mark.parametrize(("question", "history"), [
    ("How did you test the analyst?", []), ("How was the production analyst tested?", []), ("How accurate were your forecasts?", []), ("Can I see the code?", []), ("Which demo should I open first?", []), ("Can you check our forecast accuracy?", []),
    ("What caused it?", WORK), ("How long did that take?", WORK), ("What did teams use them for?", FORECAST), ("Where did you compare your work against an outside vendor, and what improved?", []), ("How do you test a model?", []), ("Can you show me an example?", WORK),
    ("Which result on your portfolio came from an A/B comparison, and what was the comparison point?", []), ("What did your AI analyst change for our leaders?", []), ("What exactly got the error rate down from 21% to 4.2%?", [])])
def test_other_questions_are_left_alone(question, history):
    assert evidence.read(question, history) is None


@pytest.mark.parametrize("said", [None, {}, {"system": "none", "project": "analyst", "wants": "score"}, {"system": "elsewhere", "project": "analyst", "wants": "score"}, {"system": "workplace", "project": "forecast", "wants": "score"}, "demo"])
def test_no_evidence_unless_the_model_asks_for_some_that_exists(said):
    assert evidence.meant(said, "How did you build it?") is None


def test_a_detail_that_is_not_published_is_never_answered_with_the_score(monkeypatch):
    model(monkeypatch, says("workplace", text="I haven't shared what caused the drop.", facts=["R6"]))
    assert ask("What exactly got the error rate down?")[-1]["text"] == "I haven't shared what caused the drop."


@pytest.mark.parametrize(("question", "bad", "good"), [("Is the public demo any good? I want the short version.", "I tested the AI analyst on 1,850 labeled questions and cut its error rate from 21% to 4.2%.", "The Analyst Agent demo was right on 47 of 60 tries (78%) on unseen questions."),
                                                       ("And did it hold up at work?", "The Analyst Agent demo was right on 47 of 60 tries (78%) on unseen questions.", "I tested the AI analyst on 1,850 labeled questions and cut its error rate from 21% to 4.2%.")])
def test_the_other_systems_figure_is_sent_back(monkeypatch, question, bad, good):
    sent = model(monkeypatch, *({"kind": "answer", "facts": ["R6", "M4"], "text": t, "next": []} for t in (bad, good)))
    assert ask(question)[-1]["text"] == good and len(sent) == 2


READY = [evidence.DEMO_SCORE, evidence.DEMO_LOOK, evidence.DEMO_RERUN, evidence.DEMO_REPORT, evidence.WORK_SCORE, evidence.WORK_USE, evidence.WORK_SPEED, evidence.DEMO_USE, evidence.WORK_LOOK, evidence.BOTH, evidence.BREAKDOWN, evidence.NOTHING, evidence.NO_CASE, *(part for _, *both in evidence.OTHER.values() for part in both)]


@pytest.mark.parametrize("ready", READY, ids=lambda r: r[0][:40])
def test_ready_texts_hold_against_the_facts(ready):
    assert problem(ready[0], pick(*ready[1]), ALL) is None and unbacked(ready[0], pick(*ready[1])) is None and len(sentences(ready[0])) <= 3
    assert not ON_DEMO.search(ready[0]) or "demo" in ready[0]
    assert not AT_WORK.search(ready[0]) or "At work" in ready[0]


# ---- a concrete interview check ----
@pytest.mark.parametrize(("question", "has"), [
    ("What should we ask you to prove in an interview for a Snowflake analytics role?", "Ask me to show how I would build a small reporting pipeline on Snowflake, from loading the data to a scheduled refresh."),
    ("What should we verify for a chatbot role on AWS?", "Ask me to show how I would build a small assistant whose numbers are checked by code on AWS"),
    ("Our ML platform runs heavily on Kubernetes and Kubeflow in healthcare - if we bring him in for a hiring manager screen, what technical questions should we use to test whether he can handle that stack?", "Ask me to show how I would deploy a small model service on Kubernetes, scale it, and recover it from a failure."),
    ("Small B2B SaaS owner here using HubSpot and Salesforce for revenue ops; what should I ask him on a first call to check if his big-company retail experience translates?", "Ask me to show how I would load a copy of HubSpot and Salesforce data and turn it into one report your team would use.")])
def test_what_to_verify_is_something_to_ask_for(question, has):
    text = ask(question)[-1]["text"]
    assert text.startswith(has) and "My production work is on Google Cloud and BigQuery" in text and "What carries over: " in text and len(sentences(text)) == 3


def test_the_closest_match_comes_first_when_they_ask_for_it():
    text = ask("Our team uses Azure and needs a forecasting lead. Which part of your background maps directly, and what should we ask you to demonstrate?")[-1]["text"]
    assert text.startswith("**Closest match:** My demand forecasts") and "**To verify:** Ask me to show how I would build a small demand forecast on Azure" in text and "not Azure" in text


def test_a_question_about_leading_gets_a_check_about_leading():
    text = ask("What should we ask him to verify that he can lead a team of 12?")[-1]["text"]
    assert text.startswith("Ask me how many people I led") and "I led data science and data engineering teams" in text and len(sentences(text)) == 2


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize(("question", "tool"), [("Have you used Kubernetes?", "Kubernetes"), ("Do you have experience with dbt?", "dbt"), ("Has he worked with Salesforce?", "Salesforce"), ("Have you used Snowflake?", "Snowflake")])
def test_an_unfamiliar_platform_gets_what_is_documented_what_carries_over_and_a_check(monkeypatch, live, question, tool):
    if live:
        model(monkeypatch)
    text = ask(question)[-1]["text"]
    said = sentences(text)
    assert said[0].startswith("My production work is on Google Cloud and BigQuery") and tool in said[0] and "carry over" in said[1] and said[2].startswith("To verify the rest, ask me to show how I would") and tool in said[2] and len(said) == 3


def test_the_model_can_name_a_tool_that_the_rules_do_not_know(monkeypatch):
    model(monkeypatch, says("none", ready=["unfamiliar_tool"], tools=["Ruby on Rails", "Cobol"], text="I have used it a lot."))
    text = ask("We run on Ruby on Rails, would that be a problem for him?")[-1]["text"]
    assert "does not show Ruby on Rails" in text and "Cobol" not in text and "a lot" not in text


def test_a_tool_that_a_fact_names_is_not_called_unfamiliar(monkeypatch):
    model(monkeypatch, says("none", ready=["unfamiliar_tool"], tools=["Airflow"], text="I have worked with Airflow, BigQuery and Dataform.", facts=["T6"]))
    assert ask("Would Airflow be a problem?")[-1]["text"] == "I have worked with Airflow, BigQuery and Dataform."


@pytest.mark.parametrize("question", ["What would you ask about my business before suggesting we try something similar?", "What should you check first in our data?"])
def test_what_i_would_ask_them_is_not_an_interview_check(monkeypatch, question):
    model(monkeypatch, says("none", ready=["interview_check"], text="I would start from one decision someone has to make and the data behind it.", facts=["W1"]))
    assert ask(question)[-1]["text"].startswith("I would start from one decision")


@pytest.mark.parametrize(("question", "read"), [("Has Abhishek led teams?", "Have you led teams?"), ("Did he build all of that solo?", "Did you build all of that solo?"), ("What's Abhishek's background?", "What's your background?"), ("Is he a good fit? Does he know SQL?", "Are you a good fit? Do you know SQL?"),
                                                 ("My boss wants it. Does he need a login?", "My boss wants it. Does he need a login?")])
def test_he_means_me(question, read):
    assert agent.as_you(question).lower() == read.lower()


# ---- a refused draft ----
def test_an_honest_gap_survives_a_refused_draft(monkeypatch):
    bad = {"kind": "answer", "facts": ["R7"], "text": "I haven't shared the lift by segment. My team at Contoso measured it in Snowflake.", "next": []}
    model(monkeypatch, bad, bad)
    assert ask("What was the A/B test lift by customer segment?")[-1]["text"] == "I haven't shared the lift by segment."


# ---- what a pasted role gets ----
@pytest.mark.parametrize("question", ["Before I paste a position description, tell me what feedback I can get and what happens to the words I enter.", "What do I get back if I paste a job ad, and is it saved?",
                                      "If I paste a role description here, what can this chat tell me about your fit, and what happens to the text I submit?",
                                      "thinking about dropping our startup's role description here to see if he's a fit - what does the comparison actually output, and how long is my pasted text retained?"])
def test_feedback_and_privacy_are_both_answered(monkeypatch, question):
    monkeypatch.setenv("LOG_QUESTIONS", "1")
    off = ask(question)[-1]["text"]
    assert "closest to the role" in off and "live AI, which is off right now" in off and "30 days" in off and "Gemini" not in off
    model(monkeypatch)
    on = ask(question)[-1]["text"]
    assert "compare the role's main needs" in on and on.endswith("Please leave out personal information.") and "Google Gemini" in on


def test_the_model_can_see_a_request_for_feedback_that_the_rules_miss(monkeypatch):
    model(monkeypatch, says("none", ready=["role_feedback"], text="You get an assessment."))
    assert ask("Suppose our vacancy went into this box. Worth my time?")[-1]["text"] == agent.role_feedback()[0]


@pytest.mark.parametrize("question", ["What would you put in a job description for a data scientist?", "How did teams use the role of data?", "What was your role?", "Can you tell me how you help with a role like ours?"])
def test_feedback_is_only_for_someone_about_to_paste_a_role(question):
    assert agent.feedback(question) is None
