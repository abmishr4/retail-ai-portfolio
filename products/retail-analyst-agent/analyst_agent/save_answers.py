"""Write the saved answers by running the agent: python -m analyst_agent.save_answers

Nothing is written unless the model answered every starter question.
"""
from __future__ import annotations

import json
import sys

from . import agent, saved_answers
from .answer import STARTERS


def main() -> int:
    answers, cost, failed = {}, 0.0, []
    for q in STARTERS:
        events = list(agent.run(q))
        done = events[-1]
        cost += done["cost_usd"]
        if done["engine"] != "gemini" or not any(e["type"] == "narrative" for e in events):
            failed.append(f"{q} ({done.get('fallback', 'declined')})")
            continue
        done["intent"] = None  # rebuilt when replayed
        answers[saved_answers.key(q)] = events
    print(f"{len(answers)} of {len(STARTERS)} answered by the model, cost ${cost:.4f}")
    if failed:
        print("Not saved. The model did not answer:", *failed, sep="\n  ")
        return 1
    saved_answers.FILE.parent.mkdir(exist_ok=True)
    body = {"fingerprint": saved_answers.fingerprint(), "answers": answers}
    saved_answers.FILE.write_text(json.dumps(body, default=str, indent=1), encoding="utf-8")
    print(f"Wrote {saved_answers.FILE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
