"""CLI.

  python -m shopassist.cli build  --per-intent 220        world + tickets (messages by WRITER model)
  python -m shopassist.cli run    --split test --out runs/teacher_test.jsonl   (AGENT model)
  python -m shopassist.cli report runs/teacher_test.jsonl

Models come from env: WRITER_URL/WRITER_MODEL/WRITER_KEY, AGENT_URL/AGENT_MODEL/AGENT_KEY.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from shopassist import tickets as T
from shopassist.agent import outcome_correct, run_ticket
from shopassist.llm import LLM
from shopassist.tools import StoreTools
from shopassist.world import build_world, fresh_copy

DATA = Path("data")


def cmd_build(a):
    world = build_world(DATA / "world.db")
    ts = T.sample_scenarios(world, a.per_intent)
    if a.limit:
        ts = ts[: a.limit]
    T.write_messages(ts, LLM.from_env("WRITER"), a.concurrency)
    T.save(ts, DATA / "tickets.jsonl")
    print(f"{len(ts)} tickets written", Counter(t.split for t in ts))


def cmd_run(a):
    ts = [t for t in T.load(DATA / "tickets.jsonl") if a.split == "all" or t.split == a.split]
    if a.intents:
        ts = [t for t in ts if t.intent in a.intents.split(",")]
    if a.limit:
        ts = ts[: a.limit]
    llm = LLM.from_env("AGENT")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["ticket_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    ts = [t for t in ts if t.ticket_id not in done]
    tmp = Path(tempfile.mkdtemp(prefix="shop_"))

    def one(t):
        stated = {int(x) for x in re.findall(r"\b\d{4}\b", t.message)}
        tools = StoreTools(fresh_copy(DATA / "world.db", tmp / f"{t.ticket_id}.db"), stated)

        def customer(question: str) -> str:
            tools.confirmed.add(t.order_id)
            return f"It's order number {t.order_id}."

        try:
            r = run_ticket(llm, tools, t.ticket_id, t.email, t.message, customer=customer)
        finally:
            tools.close()
            (tmp / f"{t.ticket_id}.db").unlink(missing_ok=True)
        row = asdict(r)
        row.update(intent=t.intent, expected_action=t.expected_action, correct=outcome_correct(t, r))
        return row

    n = ok = 0
    with ThreadPoolExecutor(a.concurrency) as pool, out.open("a") as sink:
        for row in pool.map(one, ts):
            sink.write(json.dumps(row) + "\n"); sink.flush()
            n += 1; ok += row["correct"]
            if n % 25 == 0:
                print(f"{n}/{len(ts)} correct={ok / n:.1%}", flush=True)
    print(f"done {n}, correct {ok}")


def cmd_report(a):
    rows = [json.loads(l) for l in Path(a.path).read_text().splitlines() if l.strip()]
    n = len(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["intent"]].append(r["correct"])
    wrong_money = sum(1 for r in rows if not r["correct"] and any(
        x["action"] in ("refund", "cancel") for x in r["actions"]))
    print(f"tickets {n}  resolved correctly {sum(r['correct'] for r in rows) / n:.1%}")
    print(f"unwanted refunds/cancels {wrong_money}  refusals/ticket {sum(r['refusals'] for r in rows) / n:.2f}  "
          f"invalid/ticket {sum(r['invalid'] for r in rows) / n:.2f}")
    print(f"turns/ticket {sum(len(r['turns']) for r in rows) / n:.1f}  "
          f"tokens/ticket {sum(r['prompt_tokens'] + r['completion_tokens'] for r in rows) / n:.0f}  "
          f"latency/ticket {sum(r['latency_s'] for r in rows) / n:.1f}s")
    for k in sorted(by):
        print(f"  {k:26} {sum(by[k]) / len(by[k]):6.1%}  n={len(by[k])}")


def main():
    p = argparse.ArgumentParser(prog="shopassist")
    s = p.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build"); b.add_argument("--per-intent", type=int, default=220)
    b.add_argument("--limit", type=int); b.add_argument("--concurrency", type=int, default=16)
    b.set_defaults(fn=cmd_build)
    r = s.add_parser("run"); r.add_argument("--split", default="test"); r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int); r.add_argument("--intents"); r.add_argument("--concurrency", type=int, default=16)
    r.set_defaults(fn=cmd_run)
    e = s.add_parser("report"); e.add_argument("path"); e.set_defaults(fn=cmd_report)
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
