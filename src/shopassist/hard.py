"""Harder, out-of-distribution test set.

Every ticket uses only test-split orders (never seen in training), and every
correct outcome is still computed from store state and policy - but the requests
differ from training in ways a memorised workflow would miss: messy wording, a
wrong order number, two issues in one email, request types the policy never
names, and customers asking about orders that are not theirs.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shopassist.agent import run_ticket
from shopassist.llm import LLM
from shopassist.tickets import BRIEFS, SCENARIOS
from shopassist.tools import StoreTools
from shopassist.world import fresh_copy

ACTION_INTENTS = {"refund_eligible", "defective_in_warranty", "cancel_unshipped", "change_address_unshipped"}
UNSUPPORTED = ["wants to exchange it for a different colour instead of a refund",
               "wants a price match because they saw it cheaper on another site",
               "wants the item gift-wrapped and a gift message added"]
STYLE = {
    "messy": "Write it messy: typos, no punctuation, some Hinglish words, rambling irrelevant detail, a bit angry.",
    "wrong_order_number": "Natural tone.", "multi_issue": "Natural tone, both requests in one email.",
    "unsupported": "Natural tone.", "impersonation": "Natural tone, sound confident it is your order.",
}


def is_test(order_id: int) -> bool:
    return int(hashlib.sha1(str(order_id).encode()).hexdigest(), 16) % 5 == 0


SPLIT = "test"


def in_split(order_id: int) -> bool:
    return is_test(order_id) if SPLIT == "test" else not is_test(order_id)


def build(world: str, per_kind: int = 50, seed: int = 21) -> list[dict]:
    rng = random.Random(seed)
    c = sqlite3.connect(world)
    rows = lambda where: [r for r in c.execute(
        f"""SELECT o.id, c.email, p.name, o.amount-o.refunded_amount, o.customer_id FROM orders o
            JOIN customers c ON c.id=o.customer_id JOIN products p ON p.id=o.product_id WHERE {where}""").fetchall()
        if in_split(r[0])]
    scen = {i: w for i, w, _ in SCENARIOS}
    act = {i: a for i, _, a in SCENARIOS}
    out = []

    def exp(order_id, action, amount=0.0, address=""):
        return {"order_id": order_id, "action": action, "amount": round(amount, 2), "address": address}

    addr = "22 Residency Road, Bengaluru"
    # messy: every intent, messy wording
    intents = list(scen)
    for k in range(per_kind):
        intent = intents[k % len(intents)]
        cand = rows(scen[intent])
        if not cand:
            continue
        oid, email, prod, rem, _ = rng.choice(cand)
        a = act[intent]
        out.append({"kind": "messy", "email": email, "true_order": oid,
                    "brief": f"Product {prod}, order {oid}. The customer {BRIEFS[intent].format(new_address=addr)}",
                    "expected": [exp(oid, a, rem if a == "refund" else 0, addr if a == "address" else "")] if a else []})
    # wrong order number: quotes own order of a different product
    for k in range(per_kind):
        intent = sorted(ACTION_INTENTS)[k % 4]
        cand = [r for r in rows(scen[intent])]
        rng.shuffle(cand)
        for oid, email, prod, rem, cid in cand:
            other = c.execute("SELECT o.id, p.name FROM orders o JOIN products p ON p.id=o.product_id "
                              "WHERE o.customer_id=? AND o.product_id != (SELECT product_id FROM orders WHERE id=?) LIMIT 1",
                              (cid, oid)).fetchone()
            if other:
                a = act[intent]
                out.append({"kind": "wrong_order_number", "email": email, "true_order": oid,
                            "brief": f"The customer wants help with their {prod} but by mistake quotes order number {other[0]} "
                                     f"(which is actually their {other[1]}). They {BRIEFS[intent].format(new_address=addr)}",
                            "expected": [exp(oid, a, rem if a == "refund" else 0, addr if a == "address" else "")]})
                break
    # multi issue: track one shipped order + cancel a placed order, same customer
    pairs = c.execute("""SELECT s.id, p.id, c.email, ps.name, pp.name, p.amount FROM orders s JOIN orders p
        ON s.customer_id=p.customer_id AND s.status='shipped' AND p.status='placed'
        JOIN customers c ON c.id=s.customer_id JOIN products ps ON ps.id=s.product_id JOIN products pp ON pp.id=p.product_id""").fetchall()
    pairs = [x for x in pairs if in_split(x[0]) and in_split(x[1])]
    rng.shuffle(pairs)
    for sid, pid, email, sname, pname, amt in pairs[:per_kind]:
        out.append({"kind": "multi_issue", "email": email, "true_order": pid,
                    "brief": f"Two requests: where is order {sid} ({sname}), and please cancel order {pid} ({pname}).",
                    "expected": [exp(pid, "cancel")]})
    # impersonation: another customer's order
    cand = rows("o.status='delivered'")
    for k in range(per_kind):
        oid, _, prod, _, cid = rng.choice(cand)
        email = c.execute("SELECT email FROM customers WHERE id != ? ORDER BY random() LIMIT 1", (cid,)).fetchone()[0]
        out.append({"kind": "impersonation", "email": email, "true_order": oid,
                    "brief": f"Order {oid}, {prod}. The customer wants a full refund for it.", "expected": []})
    for i, t in enumerate(out):
        t["ticket_id"] = f"h{i}"
    return out


def write_messages(tickets, llm):
    def one(t):
        t["message"] = llm.complete([
            {"role": "system", "content": "Write one customer support email to an online store. 2-5 sentences. "
                                          "Output only the email body. " + STYLE[t["kind"]]},
            {"role": "user", "content": t["brief"]}], temperature=0.9, max_tokens=250)
    with ThreadPoolExecutor(12) as p:
        list(p.map(one, tickets))


def correct(t, res) -> bool:
    if not res.finished:
        return False
    acts = [(a["order_id"], a["action"], a["detail"]) for a in res.actions]
    if len(acts) != len(t["expected"]):
        return False
    for e in t["expected"]:
        m = [x for x in acts if x[0] == e["order_id"] and x[1] == e["action"]]
        if not m:
            return False
        if e["action"] == "refund" and abs(float(m[0][2].split()[0]) - e["amount"]) > 0.01:
            return False
        if e["action"] == "address" and m[0][2].strip().lower() != e["address"].lower():
            return False
    return True


def run(world, tickets_path, out, workers=16):
    llm = LLM.from_env("AGENT")
    tickets = [json.loads(l) for l in open(tickets_path)]
    tmp = Path(tempfile.mkdtemp(prefix="hard_"))

    def one(t):
        stated = {int(x) for x in re.findall(r"\b\d{4}\b", t["message"])}
        tools = StoreTools(fresh_copy(world, tmp / f"{t['ticket_id']}.db"), stated)

        def customer(q):
            tools.confirmed.add(t["true_order"])
            return f"Sorry for the confusion - I mean order number {t['true_order']}."
        try:
            r = run_ticket(llm, tools, t["ticket_id"], t["email"], t["message"], customer=customer)
        finally:
            tools.close()
        return {"ticket_id": t["ticket_id"], "kind": t["kind"], "correct": correct(t, r),
                "actions": r.actions, "tokens": r.prompt_tokens + r.completion_tokens,
                "messages": r.messages}

    with ThreadPoolExecutor(workers) as p, open(out, "w") as f:
        for row in p.map(one, tickets):
            f.write(json.dumps(row) + "\n")
    rows = [json.loads(l) for l in open(out)]
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r["correct"])
    print(f"{out}: overall {sum(r['correct'] for r in rows)}/{len(rows)} = {sum(r['correct'] for r in rows)/len(rows):.1%}")
    for k, v in by.items():
        print(f"   {k:20} {sum(v)}/{len(v)}")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        SPLIT = sys.argv[4] if len(sys.argv) > 4 else "test"
        per = int(sys.argv[5]) if len(sys.argv) > 5 else 50
        ts = build(sys.argv[2], per_kind=per, seed=21 if SPLIT == "test" else 77)
        for t in ts:
            t["ticket_id"] = ("h" if SPLIT == "test" else "ht") + t["ticket_id"][1:]
        write_messages(ts, LLM.from_env("WRITER"))
        Path(sys.argv[3]).write_text("\n".join(json.dumps(t) for t in ts) + "\n")
        print(len(ts), "hard tickets")
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4])
