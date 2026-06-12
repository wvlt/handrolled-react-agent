"""Loop tests — the happy path and each of the five terminators, forced deterministically
by scripting the stub LLM."""

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent import run, CAP  # noqa: E402
from stub_llm import StubLLM  # noqa: E402


def _action(tool, args):
    return f"Thought: t\nAction: {tool}\nAction Input: {json.dumps(args)}"


def test_happy_path_transfers_call():
    llm = StubLLM([
        _action("find_claims", {"customer_phone_number": "0400111222"}),
        _action("get_assigned_person", {"claim_id": "12345"}),
        _action("transfer_call", {"assigned_person": "Dana Lee (adjuster)", "client_consent": True}),
        "Thought: done\nFinal Answer: Connected you to Dana Lee.",
    ])
    assert run("caller wants their adjuster", llm) == "Connected you to Dana Lee."


def test_terminates_on_final_answer_after_a_tool_call():
    llm = StubLLM([
        _action("find_claims", {"customer_phone_number": "0400111222"}),
        "Thought: done\nFinal Answer: You have 2 claims.",
    ])
    assert run("how many claims do I have?", llm) == "You have 2 claims."


def test_cycle_detection_trips_before_the_cap():
    """A silent loop of identical successful calls is caught by no-progress detection,
    cheaply, before the iteration cap is exhausted."""
    same = _action("find_claims", {"customer_phone_number": "0400111222"})
    llm = StubLLM([same] * (CAP + 5))
    out = run("loop", llm)
    assert out.startswith("Incomplete")
    assert llm.call_count < CAP


def test_error_budget_aborts_on_repeated_tool_errors():
    """Repeated tool-dispatch errors (with varied args so cycle detection doesn't fire first)
    exhaust the error budget and abort gracefully."""
    llm = StubLLM([_action("get_claim_details", {"wrong_arg": f"x{i}"}) for i in range(CAP + 5)])
    out = run("errors", llm)
    assert out.startswith("Incomplete")


def test_malformed_output_is_bounded_by_error_budget():
    llm = StubLLM(["Thought: no action and no final answer here"] * (CAP + 5))
    out = run("malformed", llm)
    assert out.startswith("Incomplete")


def test_ungrounded_final_answer_is_rejected_by_quality_gate():
    """A final answer produced without ever calling a tool fails the quality gate and is not
    returned; the loop continues, bounded by the iteration cap."""
    llm = StubLLM(["Thought: done\nFinal Answer: approved"] * (CAP + 2))
    out = run("ungrounded", llm)
    assert out.startswith("Incomplete")


def test_cap_hit_returns_graceful_partial_not_exception():
    """Two distinct successful calls alternating: neither cycle nor error budget fires, and
    the model never finalizes -> the iteration cap is the backstop, returning a graceful partial."""
    a = _action("find_claims", {"customer_phone_number": "0400111222"})
    b = _action("get_claim_details", {"claim_id": "12345"})
    llm = StubLLM([a, b] * CAP)
    out = run("never finishes", llm)
    assert out.startswith("Incomplete")
