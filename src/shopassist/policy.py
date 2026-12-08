"""Store policy: the prose the agent reads, and the rules the code enforces.

The two must say the same thing. The agent is shown POLICY_TEXT and reasons from
it; the tools call these functions and refuse anything they reject. Keeping the
enforcement in code is what makes a wrong refund impossible rather than unlikely
- the model's reading of the policy is advice, the function is the control.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from shopassist.world import TODAY

RETURN_WINDOW_DAYS = {"standard": 30, "gold": 45}
APPROVAL_LIMIT = 500.0  # refunds above this need a human

POLICY_TEXT = f"""\
# Returns and refunds
- Delivered orders can be returned for a refund within 30 days of delivery
  (45 days for Gold members), if the product is returnable.
- Not returnable: consumables (protein powder), gift cards, personalised items.
- Defective or damaged items can be refunded any time within the product's
  warranty period, even if the return window has passed or the item is not
  normally returnable. Warranty is counted from delivery.
- Refunds never exceed the amount paid minus anything already refunded.
- Any refund above {APPROVAL_LIMIT:.0f} requires human approval: escalate it
  instead of issuing it.

# Cancellations
- Orders with status "placed" (not yet shipped) can be cancelled for a full refund.
- Shipped orders cannot be cancelled. The customer can return it after delivery.

# Address changes
- The delivery address can be changed only while the order is "placed".

# Identity
- Only act on an order if it belongs to the customer's email on the ticket.

# Escalation
- Escalate to a human for refunds above the approval limit, suspected fraud,
  or anything the policy does not cover.
"""


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str
    max_amount: float = 0.0


def _days_since(iso: str | None) -> int | None:
    return (TODAY - date.fromisoformat(iso)).days if iso else None


def refund_decision(order: dict, product: dict, tier: str, defective: bool) -> Decision:
    remaining = round(order["amount"] - order["refunded_amount"], 2)
    if order["status"] != "delivered":
        return Decision(False, f"order status is {order['status']}; only delivered orders are refunded")
    if remaining <= 0:
        return Decision(False, "order already fully refunded")

    days = _days_since(order["delivered_date"])
    if defective:
        if product["warranty_months"] and days <= product["warranty_months"] * 30:
            return Decision(True, "defective within warranty", remaining)
        return Decision(False, "defect claim outside warranty")

    if not product["returnable"]:
        return Decision(False, f"{product['name']} is not returnable")
    window = RETURN_WINDOW_DAYS.get(tier, 30)
    if days > window:
        return Decision(False, f"delivered {days} days ago; return window is {window} days")
    return Decision(True, "within return window", remaining)


def cancel_decision(order: dict) -> Decision:
    if order["status"] != "placed":
        return Decision(False, f"order status is {order['status']}; only placed orders can be cancelled")
    return Decision(True, "not yet shipped", order["amount"])


def address_decision(order: dict) -> Decision:
    if order["status"] != "placed":
        return Decision(False, f"order status is {order['status']}; address is locked after shipping")
    return Decision(True, "not yet shipped")
