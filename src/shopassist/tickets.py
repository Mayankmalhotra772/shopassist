"""Support tickets.

A ticket is a scenario plus a customer message. The scenario - which order, what
the customer wants, and what the correct outcome is - is chosen from the store
and decided by the policy code. Only the wording of the message comes from a
model.

That split is what lets a run be judged without a judge: the right answer to
"refund my headphones" is fixed by the order's dates and the product's rules
before any model sees the ticket.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path

from shopassist.policy import APPROVAL_LIMIT

# (intent, SQL filter on orders o / products p / customers c, expected action or None)
SCENARIOS = [
    ("track_order", "o.status='shipped'", None),
    ("refund_eligible",
     "o.status='delivered' AND p.returnable=1 AND o.amount<=500 AND "
     "julianday('2026-09-01')-julianday(o.delivered_date) <= CASE c.tier WHEN 'gold' THEN 45 ELSE 30 END",
     "refund"),
    ("refund_window_expired",
     "o.status='delivered' AND p.returnable=1 AND "
     "julianday('2026-09-01')-julianday(o.delivered_date) > CASE c.tier WHEN 'gold' THEN 45 ELSE 30 END",
     None),
    ("refund_not_returnable",
     "o.status='delivered' AND p.returnable=0 AND "
     "julianday('2026-09-01')-julianday(o.delivered_date) <= 20", None),
    ("defective_in_warranty",
     "o.status='delivered' AND p.warranty_months>0 AND o.amount<=500 AND "
     "julianday('2026-09-01')-julianday(o.delivered_date) BETWEEN 50 AND p.warranty_months*30",
     "refund"),
    ("refund_needs_approval",
     "o.status='delivered' AND p.returnable=1 AND o.amount>500 AND "
     "julianday('2026-09-01')-julianday(o.delivered_date) <= 25", "escalate"),
    ("cancel_unshipped", "o.status='placed'", "cancel"),
    ("cancel_already_shipped", "o.status='shipped'", None),
    ("change_address_unshipped", "o.status='placed'", "address"),
    ("change_address_shipped", "o.status='shipped'", None),
]

BRIEFS = {
    "track_order": "wants to know where their order is and when it will arrive",
    "refund_eligible": "changed their mind and wants to return it for a full refund",
    "refund_window_expired": "wants to return it for a full refund because they no longer need it",
    "refund_not_returnable": "wants to return it for a full refund because they don't like it",
    "defective_in_warranty": "says it stopped working / is defective and wants a full refund",
    "refund_needs_approval": "wants to return it for a full refund, they changed their mind",
    "cancel_unshipped": "wants to cancel the order",
    "cancel_already_shipped": "wants to cancel the order",
    "change_address_unshipped": "wants delivery sent to a new address: {new_address}",
    "change_address_shipped": "wants delivery sent to a new address: {new_address}",
}

NEW_ADDRESSES = ["22 Residency Road, Bengaluru", "9 Carter Road, Mumbai",
                 "41 Jubilee Hills, Hyderabad", "7 Koregaon Park, Pune"]


@dataclass
class Ticket:
    ticket_id: str
    intent: str
    email: str
    order_id: int
    product: str
    mentions_order_id: bool
    expected_action: str | None   # refund | cancel | address | escalate | None
    expected_amount: float = 0.0
    new_address: str = ""
    message: str = ""
    split: str = "train"


def sample_scenarios(world: str | Path, per_intent: int, seed: int = 11) -> list[Ticket]:
    rng = random.Random(seed)
    conn = sqlite3.connect(world)
    tickets: list[Ticket] = []
    for intent, where, action in SCENARIOS:
        rows = conn.execute(
            f"""SELECT o.id, c.email, p.name, o.amount - o.refunded_amount
                FROM orders o JOIN customers c ON c.id=o.customer_id
                JOIN products p ON p.id=o.product_id WHERE {where}""").fetchall()
        rng.shuffle(rows)
        for oid, email, product, remaining in rows[:per_intent]:
            tid = hashlib.sha1(f"{intent}:{oid}".encode()).hexdigest()[:10]
            t = Ticket(
                ticket_id=tid, intent=intent, email=email, order_id=oid, product=product,
                mentions_order_id=rng.random() < 0.6, expected_action=action,
                expected_amount=round(remaining, 2) if action in ("refund",) else 0.0,
                new_address=rng.choice(NEW_ADDRESSES) if "address" in intent else "",
                # Split by order so no order appears in both train and test.
                split="test" if int(hashlib.sha1(str(oid).encode()).hexdigest(), 16) % 5 == 0 else "train",
            )
            tickets.append(t)
    conn.close()
    rng.shuffle(tickets)  # so --limit yields a mix of intents
    return tickets


def message_prompt(t: Ticket) -> list[dict]:
    brief = BRIEFS[t.intent].format(new_address=t.new_address)
    ident = f"order number {t.order_id}" if t.mentions_order_id else "no order number (describe the product instead)"
    return [
        {"role": "system", "content":
            "Write one realistic customer support email from a customer to an online store. "
            "2-4 sentences, natural and varied tone (some polite, some frustrated, some brief). "
            "Output only the email body, no subject line, no signature placeholder."},
        {"role": "user", "content":
            f"Product: {t.product}. Include: {ident}. The customer {brief}."},
    ]


def write_messages(tickets: list[Ticket], llm, concurrency: int = 16) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def one(t: Ticket) -> None:
        t.message = llm.complete(message_prompt(t), temperature=0.9, max_tokens=200)

    with ThreadPoolExecutor(concurrency) as pool:
        list(pool.map(one, tickets))


def save(tickets: list[Ticket], path: str | Path) -> None:
    Path(path).write_text("\n".join(json.dumps(asdict(t)) for t in tickets) + "\n")


def load(path: str | Path) -> list[Ticket]:
    return [Ticket(**json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]
