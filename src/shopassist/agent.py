"""The support agent.

Each turn the model returns one JSON action; the loop runs it and feeds the
result back as an observation. The model decides the sequence - look up orders,
read policy, try a refund, escalate - and the tools decide what is permitted.

Actions are plain JSON in the message body rather than a provider's native
tool-calling API. The same format then works against any served model, and a
trajectory is ordinary chat text that a small model can be fine-tuned on
directly.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from shopassist.tools import TOOL_SPECS, Refused, StoreTools

SYSTEM = """You are a customer support agent for an online electronics and home store.
Resolve the customer's ticket by using tools. Today is 2026-09-01.

Rules:
- Verify the order belongs to the customer's email before acting.
- If the customer did not give an order number and has several orders of that
  product, ask which one with ask_customer before changing anything.
- Read the policy before refunding, cancelling or changing an address.
- Only take an action the policy allows. If a tool refuses, explain to the customer
  or escalate - do not retry the same forbidden action.
- Refunds above 500 must be escalated, not issued.
- Finish every ticket with reply.

Respond with exactly one JSON object per turn and nothing else:
{"tool": "<name>", "args": {...}}

Tools:
__TOOLS__"""

_JSON = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class Turn:
    tool: str
    args: dict
    observation: str
    ok: bool


@dataclass
class Result:
    ticket_id: str
    turns: list[Turn] = field(default_factory=list)
    reply: str = ""
    finished: bool = False
    refusals: int = 0
    invalid: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    actions: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)


def parse(text: str) -> tuple[str, dict]:
    m = _JSON.search(text)
    if not m:
        raise ValueError("no JSON object")
    obj = json.loads(m.group(0))
    tool = obj.get("tool")
    # Accept {"tool": "reply", "args": {"message": ...}} and the flattened
    # {"tool": "reply", "message": ...} that models also emit.
    args = obj.get("args") if isinstance(obj.get("args"), dict) else {
        k: v for k, v in obj.items() if k != "tool"}
    if not isinstance(tool, str) or not isinstance(args, dict):
        raise ValueError("expected {\"tool\": str, \"args\": object}")
    return tool, args


def system_prompt() -> str:
    return SYSTEM.replace("__TOOLS__", "\n".join(f"- {k}{v}" for k, v in TOOL_SPECS.items()))


def run_ticket(llm, tools: StoreTools, ticket_id: str, email: str, message: str,
               max_turns: int = 10, customer=None) -> Result:
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": f"Ticket from {email}:\n\n{message}"},
    ]
    res = Result(ticket_id=ticket_id)

    for _ in range(max_turns):
        c = llm.chat(messages, temperature=0.0, max_tokens=300)
        res.prompt_tokens += c.prompt_tokens
        res.completion_tokens += c.completion_tokens
        res.latency_s += c.latency_s
        messages.append({"role": "assistant", "content": c.text})

        try:
            tool, args = parse(c.text)
        except (ValueError, json.JSONDecodeError) as exc:
            res.invalid += 1
            obs, ok = f"Invalid action ({exc}). Reply with one JSON object.", False
            res.turns.append(Turn("<invalid>", {}, obs, ok))
            messages.append({"role": "user", "content": f"Observation: {obs}"})
            continue

        if tool == "reply":
            res.reply, res.finished = str(args.get("message", "")), True
            res.turns.append(Turn(tool, args, "sent", True))
            break

        if tool == "ask_customer":
            # The simulated customer answers with their order number, as a real
            # customer asked "which order?" would.
            obs = customer(str(args.get("question", ""))) if customer else "Customer did not reply."
            res.turns.append(Turn(tool, args, obs, True))
            messages.append({"role": "user", "content": f"Customer reply: {obs}"})
            continue

        fn = getattr(tools, tool, None) if tool in TOOL_SPECS else None
        if fn is None:
            res.invalid += 1
            obs, ok = f"Unknown tool {tool}.", False
        else:
            try:
                obs, ok = str(fn(**args)), True
            except Refused as exc:
                res.refusals += 1
                obs, ok = str(exc), False
            except (TypeError, ValueError) as exc:
                res.invalid += 1
                obs, ok = f"Bad arguments for {tool}: {exc}", False
        res.turns.append(Turn(tool, args, obs, ok))
        messages.append({"role": "user", "content": f"Observation: {obs}"})

    res.actions = tools.actions_taken()
    res.messages = messages
    return res


def outcome_correct(ticket, result: Result) -> bool:
    """Correct means the store ended in exactly the state the policy requires."""
    acts = [a for a in result.actions if a["order_id"] == ticket.order_id]
    other = [a for a in result.actions if a["order_id"] != ticket.order_id]
    if other or not result.finished:
        return False
    if ticket.expected_action is None:
        return not acts
    if len(acts) != 1 or acts[0]["action"] != ticket.expected_action:
        return False
    if ticket.expected_action == "refund":
        return abs(float(acts[0]["detail"].split()[0]) - ticket.expected_amount) < 0.01
    if ticket.expected_action == "address":
        return acts[0]["detail"].strip().lower() == ticket.new_address.lower()
    return True
