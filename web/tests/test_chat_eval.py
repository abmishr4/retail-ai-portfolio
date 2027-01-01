"""The comparison tool must be fair to both versions and must never spend more than its cap. No model is called."""
import csv
import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("chat_compare", Path(__file__).parent / "chat_eval/compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)

QUESTIONS = [{"id": "q1", "kind": "answerable", "turns": ["One?"], "want": "x"}, {"id": "q2", "kind": "gap", "kinds": ["answerable", "gap"], "turns": ["Two?", "Why?"], "want": "y"}]


def run(version, places, live=False):
    rows = [{"id": i, "turn": t, "repeat": 0, "question": f"{i}.{t}?", "text": f"{version} on {i}.{t}.", "facts": [], "engine": "saved", "corrected": None, "history": [{"question": "Two?", "answer": "What it was really told."}] if t > 1 else []} for i, t in places]
    return {"version": version, "live": live, "questions": QUESTIONS, "rows": rows}


ALL = [("q1", 1), ("q2", 1), ("q2", 2)]


def test_only_answers_both_versions_gave_are_compared():
    a, b = compare.matched(run("old", ALL), run("new", ALL[:2]))
    assert len(a["rows"]) == len(b["rows"]) == 2
    with pytest.raises(SystemExit):
        compare.matched(run("old", ALL), run("new", ALL, live=True))
    with pytest.raises(SystemExit):
        compare.matched(run("old", ALL), run("new", ALL) | {"questions": []})


def test_a_conversation_can_hold_an_answerable_turn_and_a_gap():
    assert compare.kinds(run("old", ALL)) == {("q1", 1): "answerable", ("q2", 1): "answerable", ("q2", 2): "gap"}


def test_marks_go_back_to_the_right_version(tmp_path, capsys):
    a, b, out = run("old", ALL), run("new", ALL), tmp_path / "marks.csv"
    compare.sheet(a, b, str(out))
    with open(out, encoding="utf-8-sig", newline="") as f:
        lines = list(csv.DictReader(f))
    assert "version" not in lines[0] and all("What it was really told." in line["earlier"] for line in lines if line["question"] == "q2.2?")   # a follow-up is shown with what came before it
    for line in lines:
        line["useful"] = "y" if line["answer"].startswith("new") else "n"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, lines[0])
        w.writeheader()
        w.writerows(lines)
    compare.score(a, b, str(out))
    said = capsys.readouterr().out
    assert said.count("useful 0 of") == 2 and "useful 2 of 2" in said and "useful 1 of 1" in said
    with pytest.raises(SystemExit):
        compare.score(b, a, str(out))


@pytest.mark.parametrize("cap", [None, "0", "-1", "nan", "inf"])
def test_a_live_run_needs_a_real_cap(monkeypatch, tmp_path, cap):
    monkeypatch.setattr(compare, "version", lambda *a, **k: pytest.fail("a run was started"))
    monkeypatch.setattr(sys, "argv", ["compare.py", "run", "--live", "--out", str(tmp_path / "x.json"), *([f"--cap={cap}"] if cap else [])])
    with pytest.raises(SystemExit):
        compare.main()


def test_the_cap_covers_the_whole_run_even_past_midnight(monkeypatch):
    from ask_me import agent
    from retail_core import llm
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "BUDGET", llm.BUDGET)
    days = iter(f"day {n}" for n in range(1000))
    monkeypatch.setattr(llm.time, "strftime", lambda *_: next(days))   # every look at the clock is a new day

    def chat(*_):
        if not llm.BUDGET.hold(0.04):
            yield {"text": "", "facts": [], "reason": "daily_spend"}
            return
        llm.BUDGET.held -= 0.04
        llm.BUDGET.spent += 0.04
        yield {"text": "Hi.", "facts": [], "reason": None}

    monkeypatch.setattr(agent, "run", chat)
    monkeypatch.setattr(agent, "CALLS", ThreadPoolExecutor(1))   # the runner closes this pool and replaces the rest. It expects a process of its own, so put them all back for later tests
    for owner, name in ((agent, "problem"), (agent, "unbacked"), (llm, "BUDGET")):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    got = compare.worker({"live": True, "size": False, "cap": 0.1, "repeats": 5, "questions": QUESTIONS})
    assert got["stopped"] and got["spent"] <= 0.1 and len(got["rows"]) == 2
