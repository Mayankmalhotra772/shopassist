"""Small-model-first routing.

The distilled student handles every ticket first. A ticket goes to the 122B
teacher only when the student shows it is out of its depth: it hit a policy
refusal, emitted an invalid action, or never finished. Those signals are
observable at run time, so the router needs no extra model.

Evaluated offline: the student and the teacher each resolved every test ticket
against an identical fresh copy of the store, so the routed outcome for a ticket
is the student's result if it did not trigger escalation, else the teacher's.
Cost counts both runs for escalated tickets, since in production the student
attempt is paid for before the handoff.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path):
    return {json.loads(l)["ticket_id"]: json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()}


def needs_teacher(r: dict) -> bool:
    return r["refusals"] > 0 or r["invalid"] > 0 or not r["finished"]


def summarize(name, rows, tokens, latency, extra=""):
    n = len(rows)
    ok = sum(rows)
    print(f"{name:22} correct {ok / n:6.1%}   tokens/ticket {tokens / n:6.0f}   "
          f"latency/ticket {latency / n:5.1f}s {extra}")


def main(student_path, teacher_path, cost_ratio: float = 1.0):
    s, t = load(student_path), load(teacher_path)
    ids = sorted(set(s) & set(t))
    tok = lambda r: r["prompt_tokens"] + r["completion_tokens"]

    summarize("teacher only", [t[i]["correct"] for i in ids],
              sum(tok(t[i]) for i in ids), sum(t[i]["latency_s"] for i in ids))
    summarize("student only", [s[i]["correct"] for i in ids],
              sum(tok(s[i]) for i in ids), sum(s[i]["latency_s"] for i in ids))

    routed, tokens_small, tokens_big, lat, esc = [], 0, 0, 0.0, 0
    wrong_money_student = 0
    for i in ids:
        tokens_small += tok(s[i]); lat += s[i]["latency_s"]
        if needs_teacher(s[i]):
            esc += 1
            tokens_big += tok(t[i]); lat += t[i]["latency_s"]
            routed.append(t[i]["correct"])
        else:
            routed.append(s[i]["correct"])
    summarize("student + escalation", routed, tokens_small + tokens_big, lat,
              f"  escalated {esc / len(ids):.1%}")
    print(f"big-model tokens vs teacher-only: {tokens_big / sum(tok(t[i]) for i in ids):.1%}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
