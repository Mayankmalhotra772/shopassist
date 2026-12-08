"""Chat demo.

    AGENT_URL=... AGENT_MODEL=... uvicorn shopassist.app:app --port 8080

Each browser session gets its own copy of the store, so refunds issued in a demo
never leak between users. Every tool call and its result is returned alongside
the reply, so the agent's reasoning is visible rather than implied.
"""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from shopassist.agent import parse, system_prompt
from shopassist.llm import LLM
from shopassist.tools import TOOL_SPECS, Refused, StoreTools
from shopassist.world import build_world, fresh_copy

WORLD = Path(tempfile.gettempdir()) / "shopassist_world.db"
if not WORLD.exists():
    build_world(WORLD)

app = FastAPI(title="ShopAssist")
llm = LLM.from_env("AGENT")
sessions: dict[str, dict] = {}


class ChatIn(BaseModel):
    session_id: str | None = None
    email: str
    message: str


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/customers")
def customers(limit: int = 8):
    tools = StoreTools(WORLD)
    rows = tools.conn.execute("SELECT email FROM customers LIMIT ?", (limit,)).fetchall()
    return [r[0] for r in rows]


@app.post("/chat")
def chat(body: ChatIn):
    sid = body.session_id or uuid.uuid4().hex[:12]
    if sid not in sessions:
        db = fresh_copy(WORLD, Path(tempfile.gettempdir()) / f"shop_{sid}.db")
        sessions[sid] = {
            "tools": StoreTools(db),
            "messages": [{"role": "system", "content": system_prompt()}],
            "email": body.email,
        }
    s = sessions[sid]
    tools: StoreTools = s["tools"]
    tools.confirmed |= {int(x) for x in re.findall(r"\b\d{4}\b", body.message)}
    first = len(s["messages"]) == 1
    s["messages"].append({"role": "user", "content":
                          (f"Ticket from {s['email']}:\n\n" if first else "Customer reply: ") + body.message})

    trace = []
    for _ in range(10):
        text = llm.complete(s["messages"], max_tokens=300)
        s["messages"].append({"role": "assistant", "content": text})
        try:
            tool, args = parse(text)
        except Exception:
            s["messages"].append({"role": "user", "content": "Observation: invalid action, reply with one JSON object."})
            continue
        if tool in ("reply", "ask_customer"):
            # Accept whichever text field the model used; an empty string would
            # show the customer a blank bubble.
            reply = (args.get("message") or args.get("question") or args.get("text")
                    )
            return {"session_id": sid, "reply": reply, "trace": trace,
                    "actions": tools.actions_taken(), "awaiting_customer": tool == "ask_customer"}
        fn = getattr(tools, tool, None) if tool in TOOL_SPECS else None
        try:
            obs = str(fn(**args)) if fn else f"Unknown tool {tool}."
        except (Refused, TypeError, ValueError) as exc:
            obs = str(exc)
        trace.append({"tool": tool, "args": args, "result": obs})
        s["messages"].append({"role": "user", "content": f"Observation: {obs}"})
    return {"session_id": sid, "reply": "Sorry, I couldn't resolve that - escalating to a human.",
            "trace": trace, "actions": tools.actions_taken(), "awaiting_customer": False}
