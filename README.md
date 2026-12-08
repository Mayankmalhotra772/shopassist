# ShopAssist: Agentic Customer Support with LLM Distillation

A tool-calling support agent that resolves e-commerce tickets end to end, with every
policy rule enforced in code, plus a 3B model distilled from a 122B teacher that resolves
more held-out tickets than the teacher does.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Student](https://img.shields.io/badge/student-Qwen2.5--3B%20%2B%20LoRA-6f42c1)
![Serving](https://img.shields.io/badge/serving-vLLM%20%7C%20OpenAI--compatible-0a7d5a)
![Demo](https://img.shields.io/badge/demo-FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

## Highlights

- **Distilled 3B student resolves 99.8% (399/400) of held-out tickets** vs 96.8% for the 122B
  teacher and 56.8% for the untrained 3B, with **zero unwanted refunds or cancellations**.
- **Guardrails live in code, not the prompt.** Ownership, return window, warranty, refund cap,
  approval limit and order disambiguation are checked inside the tools; a refused action comes
  back to the agent as an observation.
- **No LLM judge.** A ticket is resolved only if the store's final state is exactly what the
  policy requires: right order, exact refund amount, correct denial or escalation.
- **The student beats its teacher on refusals** (100% vs 94.7%), with about 40x fewer parameters
  and lower per-ticket latency (4.38 s vs 5.93 s).

## Architecture

```mermaid
flowchart TB
    subgraph RT["Agent runtime"]
        direction LR
        T["Support ticket<br/>email + message"] --> L["Agent loop<br/>one JSON tool call per turn"]
        L --> RD["Read tools<br/>list_orders · get_order<br/>track_shipment · read_policy"]
        L --> WR["Action tools<br/>issue_refund · cancel_order<br/>update_address · escalate"]
        L <--> AC["ask_customer"]
        RD -->|observation| L
        WR --> G{{"Guardrails in code<br/>ownership · window / warranty<br/>refund cap · approval limit<br/>unambiguous order"}}
        G -->|"allowed: write + audit"| DB[("SQLite store")]
        G -->|"refused: reason as observation"| L
        L -->|reply| RES["Resolution<br/>scored from final store state"]
    end
    subgraph DS["Distillation pipeline"]
        direction LR
        TR["1,533 training tickets"] --> TE["122B teacher<br/>same agent loop"]
        TE --> F["Filter: keep trajectories with<br/>correct final store state<br/>and no invalid actions"]
        F --> SFT["LoRA SFT on Qwen2.5-3B-Instruct<br/>loss on agent turns only"]
        SFT --> MG["Merge LoRA into base<br/>serve with vLLM"]
        MG --> EV["Evaluate on 400<br/>held-out tickets"]
    end
```

The agent emits plain JSON actions (`{"tool": ..., "args": {...}}`) rather than a provider's
native tool-calling API, so the same loop runs against any OpenAI-compatible endpoint and every
trajectory is ordinary chat text a small model can be fine-tuned on directly. The ticket ends
when the agent calls `reply`.

## Guardrails (enforced in code)

Every order tool takes the customer's email, and every state-changing tool runs the relevant
checks before it touches the store (`tools.py`, `policy.py`):

| Check | Rule |
|---|---|
| Ownership | The order must belong to the ticket's email. "Not found" and "someone else's order" return the same message, so the tool cannot be used to probe other customers' orders. |
| Refund eligibility | Delivered orders only; within 30 days of delivery (45 for Gold); product must be returnable. Defects are refundable within the warranty period even if the window has passed. |
| Refund amount | Greater than 0 and no more than amount paid minus anything already refunded. |
| Approval limit | Refunds above 500 are refused; the agent must escalate instead. |
| Cancel / address change | Only while the order is still `placed` (not shipped). |
| Unambiguous order | If the customer did not name this order and owns more than one order of that product, the action is refused until the agent confirms with `ask_customer`. |

A refusal raises `Refused`, returned to the model as an observation it must explain or escalate.
Every write goes to an audit table, and each ticket runs on a fresh copy of the store.

**The failure that shaped the design.** In the first version, wrong refunds passed every policy
check: customers described a product instead of an order number, owned several of it, and the
agent acted on another, equally eligible order. Adding `ask_customer` and the unambiguous-order
guard took the teacher from 91.0% to 96.8% and the student from 94.2% to 99.8%, and unwanted
refunds/cancels from 18 (teacher) and 11 (student) to 0.

## Distillation

1. Run the 122B teacher through the same agent loop on the **training split only** (1,533
   tickets, split by order ID so no test order is seen in training).
2. Keep only trajectories that left the store in the correct state with no invalid action
   (`build_sft`); store state decides, no model judges. LoRA fine-tune on the agent's turns
   only, merge the adapter and serve with vLLM.

| Setting | Value (`distill.py`) |
|---|---|
| Base model | Qwen2.5-3B-Instruct |
| LoRA | rank 32, alpha 64, dropout 0.05, on q/k/v/o and gate/up/down projections |
| Optimisation | lr 1e-4 cosine, 3% warmup, 2 epochs, batch 4 x grad-accum 4 = 16, bf16 |
| Sequence / output | max length 4,096, assistant-only loss; adapter merged into `<out>-merged` |

**Why the student can beat its teacher.** 13 test tickets were solved by the student and missed
by the teacher, 12 of them requests the policy says to deny (mostly expired return windows);
only 1 went the other way. Failed teacher trajectories were filtered out before training, so the
student learned the teacher's correct behaviour and none of its policy-bending mistakes
(rejection-sampling distillation: it can beat the teacher on the filtered task, not in general).

## Evaluation

400 held-out tickets across 10 request types (track, refund, expired window, non-returnable,
defect under warranty, refund needing approval, cancel before/after shipping, address change
before/after shipping). Scored by `outcome_correct` in `agent.py` from the final store state;
`cli report` prints a per-type breakdown.

| Agent | Resolved | Unwanted refunds / cancels | Action tickets (173) | No-action tickets (227) | Latency / ticket |
|---|---|---|---|---|---|
| Qwen2.5-3B, untrained | 56.8% | 34 | 31.8% | 75.8% | 6.69 s |
| 122B teacher | 96.8% | 0 | 99.4% | 94.7% | 5.93 s |
| **Distilled 3B student** | **99.8%** | **0** | **99.4%** | **100%** | **4.38 s** |
| Distilled 3B, 4-bit | 90.5% | 1 | 78.6% | 99.6% | 8.02 s |

**Is 99.8% real?** Checked against the data in this repo:

- Test orders that also appear in training: **0** (split by order ID). Test messages identical
  to a training message: **0**.
- A "do nothing" agent scores **56.8%** (227 of 400 tickets expect no store change, e.g. a
  denial or a tracking answer). The untrained 3B lands exactly on that floor.
- To pass an action ticket the agent must act on the right order with the exact amount; the
  student does so on 172/173, the same as the teacher.
- **Limits:** test tickets share the simulated store (15 products) and the 10 request types
  with training; only orders and wording are new. This shows mastery of this workflow, not
  that a 3B model is generally stronger than a 122B one.

**Adversarial set.** `hard.py` builds an out-of-distribution set from test-split orders only:
messy wording (typos, Hinglish, rambling), a wrong order number, two requests in one email,
and requests about another customer's order, still scored from store state. Its run outputs
are not included in `runs/`; see Quickstart to regenerate them.

**Tried and dropped.** Small-model-first routing (student first, hand off to the teacher on a
refusal, invalid action or unfinished ticket; `router.py`) scored **97.8%**, below the student
alone, while escalating 101 of 400 tickets. Refusals are part of correct handling, so they are
a poor escalation signal.

## Serving footprint

| | Teacher | Student |
|---|---|---|
| Parameters | 122B | 3B (about 40x fewer) |
| bf16 weights (estimated, 2 bytes/param) | ~244 GB, sharded across GPUs | ~6 GB, one merged checkpoint on one GPU |
| Resolved (400 tickets) | 96.8% | 99.8% |
| Latency / ticket | 5.93 s | 4.38 s |
| Tokens / ticket | 3,877 | 4,017 |

Latencies are end to end per ticket from `runs/`, measured on different serving setups, so
they are an operational comparison, not a controlled benchmark. **4-bit quantization was not a
free win here**: resolution dropped to 90.5% and per-ticket latency rose to 8.02 s.

## Quickstart

Tested with Python 3.12. Run everything from the repository root.

```bash
git clone https://github.com/Mayankmalhotra772/shopassist.git && cd shopassist
python -m venv .venv && source .venv/bin/activate
pip install openai fastapi uvicorn pytest
export PYTHONPATH=src

# Re-score the included runs (no GPU or model needed)
python -m shopassist.cli report runs/student_v2_test.jsonl
python -m shopassist.router runs/student_v2_test.jsonl runs/teacher_v2_test.jsonl

# Rebuild the seeded store the tickets refer to (deterministic, seed 7)
python -c "from shopassist.world import build_world; build_world('data/world.db')"

# Run an agent on the test split against any OpenAI-compatible endpoint (vLLM needs a GPU)
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000
AGENT_URL=http://localhost:8000/v1 AGENT_MODEL=Qwen/Qwen2.5-3B-Instruct \
  python -m shopassist.cli run --split test --out runs/my_run.jsonl
python -m shopassist.cli report runs/my_run.jsonl

# Chat demo with a live tool trace at http://localhost:8080
AGENT_URL=... AGENT_MODEL=... uvicorn shopassist.app:app --port 8080
```

**Distill your own student** (GPU, plus `pip install torch transformers peft trl datasets`):

```bash
AGENT_URL=<teacher-endpoint> AGENT_MODEL=<teacher> \
  python -m shopassist.cli run --split train --out runs/teacher_train.jsonl
python -m shopassist.distill sft runs/teacher_train.jsonl data/tickets.jsonl data/sft.jsonl
python -m shopassist.distill train data/sft.jsonl Qwen/Qwen2.5-3B-Instruct out/student
vllm serve out/student-merged --port 8000
```

**Regenerate data** (weights, adapters and the SQLite file are not committed):

```bash
WRITER_URL=... WRITER_MODEL=... python -m shopassist.cli build --per-intent 220   # store + tickets
WRITER_URL=... WRITER_MODEL=... python -m shopassist.hard build data/world.db data/hard_test.jsonl
AGENT_URL=... AGENT_MODEL=... python -m shopassist.hard run data/world.db data/hard_test.jsonl runs/hard_x.jsonl
```

## Project layout

```
shopassist/
├── src/shopassist/
│   ├── world.py       seeded SQLite store: 400 customers, 4,000 orders, 15 products
│   ├── policy.py      policy text shown to the agent + the functions that enforce it
│   ├── tools.py       guarded store tools; every refusal returns a reason
│   ├── agent.py       JSON-action agent loop and outcome scoring from store state
│   ├── tickets.py     10 scenarios with code-computed outcomes; an LLM writes only the wording
│   ├── llm.py         OpenAI-compatible client (vLLM or any hosted endpoint)
│   ├── distill.py     trajectory filtering, LoRA SFT, adapter merge
│   ├── hard.py        out-of-distribution ticket builder and runner
│   ├── router.py      offline small-model-first routing simulation
│   ├── cli.py         build / run / report
│   ├── app.py         FastAPI chat demo, per-session store copy
│   └── static/index.html
├── data/tickets.jsonl    1,933 synthetic tickets (1,533 train / 400 test)
├── runs/                 scored transcripts on the 400 test tickets: base3b, teacher_v2,
│                         student_v2, student_4bit; teacher/student = before the order guard
└── tests/test_tools.py   guardrail unit tests
```

All customers, orders and ticket messages are synthetic: names and emails are drawn from fixed
lists in `world.py`, and the store is rebuilt identically from its seed.

## Testing

```bash
PYTHONPATH=src pytest -q
```

Six tests hit the guardrails on a freshly built store: other customers' orders are invisible,
out-of-window and over-limit refunds are refused, shipped orders cannot be cancelled, an order
cannot be refunded twice, and an unnamed order among several needs confirmation first.

**Author:** Mayank Malhotra, M.Tech CSE, IIT Hyderabad · mayankmalhotra772@gmail.com
