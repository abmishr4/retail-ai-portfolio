"""Score the router on the question set: python products/retail-analyst-agent/eval/run_eval.py

A question counts as correct only if every labelled field matches (intent,
metric, period, filters and, where given, dimension and ranking).
"""
from __future__ import annotations

import json
from pathlib import Path

from analyst_agent.router import parse

QUESTIONS = Path(__file__).with_name("questions.json")
FIELDS = ["kind", "metric", "dimension", "filters", "ascending", "rank_by", "top_n"]


def score() -> list[dict]:
    out = []
    for case in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        last = parse(case["after"]) if "after" in case else None
        got = parse(case["q"], last)
        miss = {k: (case[k], getattr(got, k)) for k in FIELDS if k in case and getattr(got, k) != case[k]}
        for k in ("start", "end"):
            have = str(getattr(got.period, k)) if got.period else None
            if k in case and have != case[k]:
                miss[k] = (case[k], have)
        out.append({"q": case["q"], "kind": case["kind"], "miss": miss})
    return out


if __name__ == "__main__":
    res = score()
    for r in res:
        if r["miss"]:
            print("MISS", r["q"], r["miss"])
    ok = sum(not r["miss"] for r in res)
    print(f"{ok} of {len(res)} questions fully correct ({ok / len(res):.0%})")
