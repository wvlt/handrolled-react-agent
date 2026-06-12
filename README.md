# Hand-rolled ReAct agent (no framework)

A small, readable **ReAct agent loop written from scratch** — no agent framework — to make the
mechanics explicit: the reason→act→observe loop, tools as selection contracts, a robust output
parser, and the unglamorous part nobody demos: **the termination logic that stops an agent from
looping forever or finishing on a confidently-wrong answer.**

The example domain is a small insurance-claims assistant (fake tools, canned data), but the
interesting parts are domain-agnostic.

## Why
Frameworks will build you an agent in ten lines. This repo deliberately does the opposite — it
hand-rolls what those frameworks abstract, so you can *see* (and debug, and reason about) the loop,
the parsing, and every failure mode. A managed tool-use API (e.g. Bedrock Converse's structured
`toolUse` block + `stopReason`) gives you a lot of this for free; building it by hand is how you
learn what "for free" actually means.

## The loop, in one breath
Each turn: build a prompt (system + tool descriptions + running transcript) → call the model
(stopping it before it can fabricate its own `Observation:`) → parse the output into an **Action**,
a **Final Answer**, or **Malformed** → act / answer / recover → repeat until a terminator fires.

## The five terminators (what stops an infinite loop)
1. **Terminal / final-answer signal** — the model *proposes* stopping.
2. **Quality gate** — the orchestrator *authorizes* stopping. On reject, loop again within the
   **same** iteration budget (never a fresh one). *Two keys: model proposes, orchestrator authorizes.*
3. **No-progress / cycle detection** — hashes `(tool, args)` and trips on a silent repeated-call
   loop **before** the cap, cheaply.
4. **Error budget** — bounds repeated tool failures and malformed output.
5. **Iteration cap** — the guaranteed backstop; on cap-hit it returns a **graceful partial**, not a crash.

## Tools as contracts
Each tool's *description* is the contract the model selects on, so they're written to be
unambiguous and non-overlapping (e.g. "claim details" and "who's assigned" are deliberately
**separate** tools, so the model can't confuse them). A tool the model can't see in the prompt is
a tool it can't pick.

## Parser robustness
Hand-parsing the model's text means owning the edge cases: whole-text (multi-line-safe) extraction,
consistent markers, `stop_markers` so a hallucinated `Observation:` can't leak in, malformed output
classified rather than crashed, and a precedence rule (Final Answer wins over Action — bias away
from firing a side-effecting tool on an ambiguous signal).

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/agent.py      # scripted happy path: a full reason->act->observe->answer cycle
pytest                   # the parser + loop terminator tests
```

The model is a **deterministic stub** (`stub_llm.py`) so the loop's edge cases are forced and
repeatable at zero cost. The loop calls the model through a thin `generate(prompt) -> str` seam, so
swapping in a real model (Bedrock, OpenAI, etc.) is a one-line change.

## Layout
```
src/
  agent.py      # the ReAct loop + terminators
  parser.py     # text -> Action | FinalAnswer | Malformed
  tools.py      # 5 fake claims tools + registry + prompt rendering
  stub_llm.py   # deterministic scripted model stand-in
tests/          # parser regression suite + loop terminator tests
```

## License
MIT — see [LICENSE](LICENSE).
