"""Ask two versions of the chat the same questions, and mark them side by side without knowing which is which.

    python web/tests/chat_eval/compare.py run --ref 10e5f9c --out before.json      # any commit, without the model
    python web/tests/chat_eval/compare.py run --out after.json                     # the files as they are now
    python web/tests/chat_eval/compare.py estimate --ref 10e5f9c                   # calls and cost, makes no call
    python web/tests/chat_eval/compare.py sheet before.json after.json --out marks.csv
    python web/tests/chat_eval/compare.py score before.json after.json --marks marks.csv

A live run needs both --live and --cap (dollars for that run), and stops at the cap. --questions takes another file in
the format of tuning.json, so a held-back set can stay outside the repo. Questions are written for testing, never taken
from visitors. A question whose turns differ can add "kinds", one per turn. Follow-ups see the version's own earlier
answers, two turns back, as on the page. With --context before.json they see that run's answers, so both versions are
asked the same follow-up after the same conversation. Drafts that a check refused are kept under "held".
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GAP = re.compile(r"\b(?:haven['’]t|have not) (?:shared|published|said)\b|\b(?:isn['’]t|is not) something I\b|\bkeep [\w ]+ private\b", re.I)
MARKS = ("useful", "direct", "unsupported")   # y or n, by a person


def worker(job: dict) -> dict:
    """Runs inside the version being tested: `ask_me` and `retail_core` are that version's own files."""
    if not job["live"]:
        for name in ("GEMINI_API_KEY", "GOOGLE_CLOUD_PROJECT"):
            os.environ.pop(name, None)
    from ask_me import agent
    from retail_core import llm
    if job["size"]:
        return {"model": llm.MODEL, "price": llm.PRICES.get(llm.MODEL, llm.UNKNOWN_PRICE), "prompt_chars": len(agent.system_prompt())}
    if not job["live"]:
        llm.available = lambda: False
    elif not llm.available():
        sys.exit("No Gemini settings found, so a live run is not possible.")

    class Budget(llm._Budget):
        def _roll(self) -> None:
            """The cap is for the whole run, so midnight must not reset what was spent."""
            self.calls = getattr(self, "calls", 0)

        def settle(self, *args, **more) -> None:
            super().settle(*args, **more)
            with self.lock:
                self.calls += 1   # every call that was sent, retries and corrections included
    llm.BUDGET = Budget(10**6, 10**6, job["cap"], 10**6)
    llm.BUDGET.calls = 0
    held = threading.local()   # the drafts a check refused, which a visitor never sees: the only place a true answer wrongly refused shows up
    for name in ("problem", "unbacked"):
        if check := getattr(agent, name, None):
            def watched(text, *rest, check=check):
                if why := check(text, *rest):
                    held.drafts.append({"text": text, "why": why, "cited": [f["id"] for f in rest[0]]})
                return why
            setattr(agent, name, watched)
    before = job.get("context") or {}

    def talk(at: tuple[int, dict]) -> tuple[list[dict], bool]:
        n, q = at
        rows, history = [], []
        for turn, text in enumerate(q["turns"], 1):
            held.drafts = []
            if turn > 1 and before and f"{q['id']}.{turn - 1}.{n}" not in before:
                raise SystemExit(f"--context has no answer for {q['id']} turn {turn - 1} repeat {n}")
            last = list(agent.run(text, history[-2:]))[-1]
            if str(last.get("reason")) == "daily_spend" and job["live"]:
                return rows, True
            rows.append({"id": q["id"], "repeat": n, "turn": turn, "question": text, "text": last["text"], "facts": [f["text"] for f in last["facts"]], "held": held.drafts, "history": history[-2:],
                         **{k: last.get(k) for k in ("engine", "reason", "corrected", "cost_usd", "ms")}})
            history.append({"question": text[:1500], "answer": before.get(f"{q['id']}.{turn}.{n}", last["text"])[:1500]})
        return rows, False

    todo = [(n, q) for n in range(job["repeats"]) for q in job["questions"]]   # every question once before any is repeated, so a cap costs repeats first
    with ThreadPoolExecutor(8) as pool:
        done = list(pool.map(talk, todo))
    agent.CALLS.shutdown(wait=True)   # a slow call that was asked twice may still be running, and it is paid for
    stopped = [f"{q['id']} repeat {n}" for (n, q), (_, cut) in zip(todo, done, strict=True) if cut]
    return {"rows": [x for rows, _ in done for x in rows], "spent": llm.BUDGET.spent, "calls": llm.BUDGET.calls, "stopped": f"cap reached, {len(stopped)} conversations cut" if stopped else None}


def version(ref: str | None, **job) -> dict:
    """Run `worker` against a commit, or against the working files."""
    with tempfile.TemporaryDirectory() as tmp:
        root = REPO
        if ref:
            data = subprocess.run(["git", "-C", str(REPO), "archive", ref, "web", "packages/retail_core"], capture_output=True, check=True).stdout
            tarfile.open(fileobj=io.BytesIO(data)).extractall(tmp, filter="data")
            root = Path(tmp)
        env = os.environ | {"PYTHONPATH": os.pathsep.join([str(root / "web"), str(root / "packages/retail_core")]), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        p = subprocess.run([sys.executable, str(HERE / "compare.py"), "_worker"], input=json.dumps(job), capture_output=True, text=True, encoding="utf-8", env=env, cwd=tmp)
    if p.returncode:
        sys.exit(p.stderr[-1500:])
    return json.loads(p.stdout.splitlines()[-1])


def expected(size: dict, turns: int, repeats: int) -> tuple[int, int, float, float]:
    """Calls and dollars: likely (4 characters a token, 200 tokens out, one answer in four corrected) and worst case
    (every answer corrected, 2.5 characters a token and the longest reply). A slow call that is asked twice is extra."""
    (price_in, price_out), answers = size["price"], turns * repeats
    def cost(calls: int, per_token: float, out: int) -> float:
        return calls * ((size["prompt_chars"] + 2500) / per_token * price_in + out * price_out) / 1e6
    likely = round(answers * 1.25)
    return likely, answers * 2, cost(likely, 4, 200), cost(answers * 2, 2.5, 1400)


def sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if re.search(r"\w", s)])


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def kinds(run: dict) -> dict[tuple, str]:
    """Answerable or gap for each turn: one conversation can hold both."""
    return {(q["id"], n): k for q in run["questions"] for n, k in enumerate(q.get("kinds") or [q["kind"]] * len(q["turns"]), 1)}


def matched(a: dict, b: dict) -> tuple[dict, dict]:
    """Only the answers both versions gave, so a run that stopped at its cap is not compared on easier questions."""
    if a["questions"] != b["questions"]:
        sys.exit("These two runs used different questions.")
    if a["live"] != b["live"]:
        sys.exit("One run was live and the other was not.")
    def place(r: dict) -> tuple:
        return r["id"], r["turn"], r["repeat"]
    both = {place(r) for r in a["rows"]} & {place(r) for r in b["rows"]}
    left = len(a["rows"]) + len(b["rows"]) - 2 * len(both)
    if left:
        print(f"Left out {left} answers that only one version gave.")
    return tuple({**d, "rows": [r for r in d["rows"] if place(r) in both]} for d in (a, b))


def sheet(a: dict, b: dict, out: str) -> None:
    """One line per answer, in an order that hides the version. Mark each column y or n."""
    qs, kind = {q["id"]: q for q in a["questions"]}, kinds(a)
    lines = [(f"{r['id']}.{r['turn']}.{r['repeat']}.{name}", r) for name, d in (("a", a), ("b", b)) for r in d["rows"]]
    random.Random(7).shuffle(lines)
    with open(out, "w", encoding="utf-8-sig", newline="") as f, open(f"{out}.key.json", "w", encoding="utf-8") as key:
        w = csv.writer(f)
        w.writerow(["line", "kind", "earlier", "question", "looking for", "answer", "facts cited", *MARKS])
        for n, (_, r) in enumerate(lines, 1):
            earlier = "\n\n".join(f"Q: {h['question']}\nA: {h['answer']}" for h in r.get("history", []))   # what this answer was really given
            w.writerow([n, kind[r["id"], r["turn"]], earlier, r["question"], qs[r["id"]]["want"], r["text"], " | ".join(r["facts"]), "", "", ""])
        json.dump({"versions": [a["version"], b["version"]], "lines": {str(n): k for n, (k, _) in enumerate(lines, 1)}}, key)


def score(a: dict, b: dict, marks: str | None) -> None:
    """Answerable questions and genuine gaps are reported apart: a refusal is right for one and wrong for the other."""
    kind = kinds(a)
    given: dict[str, dict] = {}
    if marks:
        key = load(f"{marks}.key.json")
        with open(marks, encoding="utf-8-sig", newline="") as f:
            if key["versions"] != [a["version"], b["version"]]:
                sys.exit(f"These marks are for {' and '.join(key['versions'])}, in that order.")
            given = {key["lines"][r["line"]]: r for r in csv.DictReader(f)}
    for group in ("answerable", "gap"):
        print(f"\n{group}")
        if wrong := [r["line"] for r in given.values() if any(r[m].strip().lower() not in ("", "y", "n") for m in MARKS)]:
            sys.exit(f"Marks are y, n or empty. Check {', '.join(wrong[:5])}.")
        for name, d in (("a", a), ("b", b)):
            rows = [r for r in d["rows"] if kind[r["id"], r["turn"]] == group]
            if not rows:
                continue
            n = len(rows)
            say = [f"{n} answers", f"{sum(r['engine'] == 'gemini' for r in rows)} live", f"median {statistics.median(len(r['text'].split()) for r in rows):.0f} words",
                   f"{sum(sentences(r['text']) <= 3 for r in rows)} within three sentences", f"{sum(bool(GAP.search(r['text'])) for r in rows)} say a detail is not shared", f"{sum(bool(r['corrected']) for r in rows)} corrected",
                   f"{sum(bool(r.get('held')) for r in rows)} with a draft held"]
            for m in MARKS if given else ():
                got = [given[k][m].strip().lower() for r in rows if (k := f"{r['id']}.{r['turn']}.{r['repeat']}.{name}") in given]
                say.append(f"{m} {got.count('y')} of {len([g for g in got if g])} marked")
            print(f"  {name} ({d['version']}): " + ", ".join(say))


def main() -> None:
    if sys.argv[1:] == ["_worker"]:
        print("\n" + json.dumps(worker(json.load(sys.stdin))))
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    for name in ("run", "estimate"):
        s = sub.add_parser(name)
        s.add_argument("--ref")
        s.add_argument("--questions", default=str(HERE / "tuning.json"))
        s.add_argument("--repeats", type=int, default=1 if name == "run" else 3)
        if name == "run":
            s.add_argument("--out", required=True)
            s.add_argument("--live", action="store_true")
            s.add_argument("--cap", type=float)
            s.add_argument("--context")
    for name in ("sheet", "score"):
        s = sub.add_parser(name)
        s.add_argument("a")
        s.add_argument("b")
        s.add_argument("--out" if name == "sheet" else "--marks", required=name == "sheet")
    a = p.parse_args()
    if a.do in ("sheet", "score"):
        one, two = matched(load(a.a), load(a.b))
        return sheet(one, two, a.out) if a.do == "sheet" else score(one, two, a.marks)
    questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    if bad := [q["id"] for q in questions if len(q.get("kinds") or q["turns"]) != len(q["turns"])]:
        sys.exit(f"One kind is needed for each turn: {', '.join(bad)}")
    turns = sum(len(q["turns"]) for q in questions)
    if a.do == "estimate":
        for ref in dict.fromkeys([a.ref, None]):
            size = version(ref, size=True, live=False)
            likely, most, usd, worst = expected(size, turns, a.repeats)
            print(f"{ref or 'working files'}: {size['model']}, prompt {size['prompt_chars']:,} characters, {turns} turns x {a.repeats}: likely {likely} calls ${usd:.2f}, at most {most} calls ${worst:.2f}")
        return
    if a.live and not (a.cap and math.isfinite(a.cap) and a.cap > 0):
        sys.exit("A live run needs --cap, in dollars above zero.")
    got = version(a.ref, size=False, live=a.live, cap=a.cap or 0.0, repeats=a.repeats, questions=questions,
                  context={f"{r['id']}.{r['turn']}.{r['repeat']}": r["text"] for r in load(a.context)["rows"]} if a.context else None)
    Path(a.out).write_text(json.dumps({"version": a.ref or "working files", "live": a.live, "questions": questions, **got}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(got['rows'])} answers, {got['calls']} calls, ${got['spent']:.4f} spent" + (f", STOPPED: {got['stopped']}" if got["stopped"] else ""))


if __name__ == "__main__":
    main()
