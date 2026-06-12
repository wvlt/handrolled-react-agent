"""The hand-rolled ReAct loop: reason -> act -> observe -> terminate.

Wires together the model (a swappable seam), the parser, and the tools — with no framework.

Five loop-control terminators stop it looping forever or finishing on a bad answer:
  1. terminal / final-answer signal  (the model *proposes* stop)
  2. quality / success gate          (the orchestrator *authorizes* stop; on reject, loop again
                                      within the SAME iteration budget — never a fresh one)
  3. no-progress / cycle detection   (hash (tool_name, args); trips before the cap on a silent loop)
  4. error budget                    (repeated tool failures / malformed output)
  5. iteration cap                   (the backstop; on cap-hit return a graceful partial, not a crash)

Two-key model: the model proposes termination; the orchestrator authorizes it.
"""
from parser import parse, Action, FinalAnswer, Malformed
from tools import tools, render_tool_descriptions
import json
from stub_llm import StubLLM

CAP = 10
ERROR_BUDGET = 3
CYCLE_K = 3

def run(goal: str, llm: StubLLM) -> str:
  transcript = [f"Goal: {goal}"]
  count = 0
  error_count = 0
  recent = []
  tool_called = False

  while count < CAP:
    count += 1
    text = llm.generate(prompt(transcript), stop_sequence=["Observation:"])
    step = parse(text)

    if isinstance(step, FinalAnswer):
      if gate_ok(step.answer, tool_called):
        return step.answer
      transcript.append("Observation: answer rejected by quality gate — you must call a tool to ground your answer before finalising.")
      continue

    if isinstance(step, Action):
      if is_cycle(step, recent):
        return graceful_partial(transcript)
      tool_name, args = step.tool_name, step.args
      if tool_name not in tools:
        transcript.append("Observation: tool not found - " + tool_name)
        continue
      tool_called = True
      try:
        result = tools[tool_name](**args)
      except Exception as e:
        transcript.append("Observation: tool error - " + str(e))
        error_count += 1
        if error_count >= ERROR_BUDGET:
          return graceful_partial(transcript)
        continue
      transcript.append("Observation: " + json.dumps(result))
      continue
    
    if isinstance(step, Malformed):
      error_count += 1
      if error_count >= ERROR_BUDGET:
        return graceful_partial(transcript)
      transcript.append("Observation: malformed - " + step.reason)
      continue

  return graceful_partial(transcript)

def prompt(transcript: list[str]) -> str:
  return SYSTEM + render_tool_descriptions() + "\n".join(transcript) + "\nThought:"

# NOTE: before swapping in a real model, SYSTEM should also teach the ReAct *format* —
# "emit Thought: then EITHER Action:+Action Input:(JSON) OR Final Answer:; never write
# Observation: yourself". With the scripted stub it doesn't matter; with a real model it does.
SYSTEM = """
You are a helpful claims assistant that can use the following tools to help the user.
"""

def is_cycle(action, recent):
  key = (action.tool_name, json.dumps(action.args))
  recent.append(key)
  return recent[-CYCLE_K:].count(key) >= CYCLE_K

def graceful_partial(transcript):
    return "Incomplete: hit a limit before a grounded answer. Progress so far: " + "\n".join(transcript)

def gate_ok(answer, tool_called):
    return tool_called

def main():
    # A scripted happy path so `python agent.py` shows a full reason->act->observe cycle.
    # (Edge cases are covered in tests/test_loop.py.)
    script = [
        'Thought: I have a phone number; find their claims.\nAction: find_claims\nAction Input: {"customer_phone_number": "0400111222"}',
        'Thought: Claim 12345 is the one; who is assigned?\nAction: get_assigned_person\nAction Input: {"claim_id": "12345"}',
        'Thought: Dana is assigned; transfer with consent.\nAction: transfer_call\nAction Input: {"assigned_person": "Dana Lee (adjuster)", "client_consent": true}',
        'Thought: Call connected.\nFinal Answer: You are now connected to Dana Lee, the adjuster on claim 12345.',
    ]
    goal = "Caller from 0400111222 wants to speak to the person handling their claim."
    print(run(goal, StubLLM(script)))

if __name__ == "__main__":
    main()