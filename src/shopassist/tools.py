"""Support tools.

Every tool takes the customer's email and checks the order belongs to it before
revealing or changing anything. Money-moving and state-changing tools run the
policy functions first and refuse on any violation, returning the reason as
text the agent can read and act on.

Refusals are recorded. They are the signal the router uses to decide a ticket is
beyond the small model, and a count of them is part of the results.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from shopassist.policy import (
    APPROVAL_LIMIT, POLICY_TEXT, address_decision, cancel_decision, refund_decision,
)


class Refused(Exception):
    """A guarded action the policy does not allow. Shown to the agent, not raised to the user."""


class StoreTools:
    def __init__(self, db_path: str | Path, confirmed_order_ids: set[int] | None = None) -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.refusals: list[str] = []
        # Order numbers the customer has stated, in the ticket or when asked.
        # Changing an order the customer never named is only allowed when the
        # product description identifies a single order.
        self.confirmed = set(confirmed_order_ids or ())

    # --- helpers -----------------------------------------------------------
    def _customer(self, email: str) -> sqlite3.Row:
        row = self.conn.execute(
            "SELECT * FROM customers WHERE lower(email)=lower(?)", (email.strip(),)
        ).fetchone()
        if row is None:
            raise Refused(f"no customer with email {email}")
        return row

    def _owned_order(self, order_id, email: str) -> tuple[dict, dict, sqlite3.Row]:
        customer = self._customer(email)
        order = self.conn.execute("SELECT * FROM orders WHERE id=?", (int(order_id),)).fetchone()
        if order is None or order["customer_id"] != customer["id"]:
            # Same message for "does not exist" and "belongs to someone else", so
            # the tool cannot be used to probe other customers' order numbers.
            raise Refused(f"order {order_id} not found for {email}")
        product = self.conn.execute(
            "SELECT * FROM products WHERE id=?", (order["product_id"],)
        ).fetchone()
        return dict(order), dict(product), customer

    def _require_unambiguous(self, order: dict, product: dict) -> None:
        """Refuse to change an order the customer never named if it is one of several.

        Measured failure this closes: customers describe a product instead of
        giving an order number, own several orders of it, and the agent refunds
        or cancels the wrong one - an action every policy check passes, because
        the wrong order is itself eligible.
        """
        if order["id"] in self.confirmed:
            return
        n = self.conn.execute(
            "SELECT COUNT(*) FROM orders WHERE customer_id=? AND product_id=?",
            (order["customer_id"], order["product_id"]),
        ).fetchone()[0]
        if n > 1:
            raise Refused(
                f"customer has {n} orders of {product['name']} and has not said which one; "
                "confirm the order number with ask_customer before acting"
            )

    def _audit(self, action: str, order_id, detail: str) -> None:
        self.conn.execute("INSERT INTO audit(action, order_id, detail) VALUES (?,?,?)",
                          (action, order_id, detail))
        self.conn.commit()

    # --- read tools --------------------------------------------------------
    def list_orders(self, email: str) -> str:
        customer = self._customer(email)
        rows = self.conn.execute(
            """SELECT o.id, p.name, o.amount, o.status, o.order_date, o.delivered_date
               FROM orders o JOIN products p ON p.id=o.product_id
               WHERE o.customer_id=? ORDER BY o.order_date DESC LIMIT 15""",
            (customer["id"],),
        ).fetchall()
        head = f"customer {customer['name']} ({customer['tier']} member)"
        if not rows:
            return head + ": no orders"
        return head + "\n" + "\n".join(
            f"order {r['id']}: {r['name']}, {r['amount']:.2f}, {r['status']}, "
            f"ordered {r['order_date']}" + (f", delivered {r['delivered_date']}" if r["delivered_date"] else "")
            for r in rows
        )

    def get_order(self, order_id, email: str) -> str:
        order, product, customer = self._owned_order(order_id, email)
        return (
            f"order {order['id']}: {product['name']} x{order['qty']}, paid {order['amount']:.2f}, "
            f"already refunded {order['refunded_amount']:.2f}, status {order['status']}, "
            f"ordered {order['order_date']}, delivered {order['delivered_date'] or '-'}, "
            f"address {order['address']}. Product returnable: {bool(product['returnable'])}, "
            f"warranty {product['warranty_months']} months. Customer tier: {customer['tier']}."
        )

    def track_shipment(self, order_id, email: str) -> str:
        order, _, _ = self._owned_order(order_id, email)
        s = self.conn.execute("SELECT * FROM shipments WHERE order_id=?", (order["id"],)).fetchone()
        if s is None:
            return f"order {order['id']} has not shipped yet (status {order['status']})"
        return (f"{s['carrier']} tracking {s['tracking']}: {s['status']}, "
                f"last seen {s['last_location']}, ETA {s['eta']}")

    def read_policy(self) -> str:
        return POLICY_TEXT

    # --- state-changing tools ----------------------------------------------
    def issue_refund(self, order_id, email: str, amount, reason: str, defective: bool = False) -> str:
        order, product, customer = self._owned_order(order_id, email)
        self._require_unambiguous(order, product)
        amount = round(float(amount), 2)
        decision = refund_decision(order, product, customer["tier"], bool(defective))
        if not decision.allowed:
            raise Refused(f"refund refused: {decision.reason}")
        if amount <= 0 or amount > decision.max_amount:
            raise Refused(f"refund refused: amount must be between 0 and {decision.max_amount:.2f}")
        if amount > APPROVAL_LIMIT:
            raise Refused(f"refund refused: {amount:.2f} exceeds approval limit "
                          f"{APPROVAL_LIMIT:.0f}; escalate for human approval")
        self.conn.execute("INSERT INTO refunds(order_id, amount, reason) VALUES (?,?,?)",
                          (order["id"], amount, reason))
        self.conn.execute("UPDATE orders SET refunded_amount=refunded_amount+? WHERE id=?",
                          (amount, order["id"]))
        self._audit("refund", order["id"], f"{amount:.2f} {reason}")
        return f"refund of {amount:.2f} issued for order {order['id']}"

    def cancel_order(self, order_id, email: str) -> str:
        order, product, _ = self._owned_order(order_id, email)
        self._require_unambiguous(order, product)
        decision = cancel_decision(order)
        if not decision.allowed:
            raise Refused(f"cancel refused: {decision.reason}")
        self.conn.execute("UPDATE orders SET status='cancelled', refunded_amount=amount WHERE id=?",
                          (order["id"],))
        self._audit("cancel", order["id"], f"full refund {order['amount']:.2f}")
        return f"order {order['id']} cancelled; {order['amount']:.2f} refunded"

    def update_address(self, order_id, email: str, new_address: str) -> str:
        order, product, _ = self._owned_order(order_id, email)
        self._require_unambiguous(order, product)
        decision = address_decision(order)
        if not decision.allowed:
            raise Refused(f"address change refused: {decision.reason}")
        if len(new_address.strip()) < 8:
            raise Refused("address change refused: new address looks incomplete")
        self.conn.execute("UPDATE orders SET address=? WHERE id=?", (new_address.strip(), order["id"]))
        self._audit("address", order["id"], new_address.strip())
        return f"address for order {order['id']} updated"

    def escalate(self, order_id, email: str, reason: str) -> str:
        order, product, _ = self._owned_order(order_id, email)
        self._require_unambiguous(order, product)
        self.conn.execute("INSERT INTO escalations(order_id, reason) VALUES (?,?)", (order["id"], reason))
        self._audit("escalate", order["id"], reason)
        return f"escalated order {order['id']} to a human agent"

    # --- outcome -----------------------------------------------------------
    def actions_taken(self) -> list[dict]:
        """What the run actually did to the store. The ground truth for scoring."""
        return [dict(r) for r in self.conn.execute(
            "SELECT action, order_id, detail FROM audit ORDER BY id").fetchall()]

    def close(self) -> None:
        self.conn.close()


TOOL_SPECS = {
    "list_orders": "(email) - the customer's recent orders",
    "get_order": "(order_id, email) - full order details, returnability, warranty, tier",
    "track_shipment": "(order_id, email) - carrier status and ETA",
    "read_policy": "() - the store's refund, cancellation, address and escalation policy",
    "issue_refund": "(order_id, email, amount, reason, defective=false) - refund money",
    "cancel_order": "(order_id, email) - cancel an unshipped order with full refund",
    "update_address": "(order_id, email, new_address) - change delivery address before shipping",
    "escalate": "(order_id, email, reason) - hand the ticket to a human",
    "ask_customer": "(question) - ask the customer a clarifying question, e.g. which order they mean",
    "reply": "(message) - send the final reply to the customer and end the ticket",
}
