"""Parser regression suite — adversarial cases.

Each case maps to a robustness property:
  - multi-line extraction (whole-text split, not line-by-line)
  - marker consistency (detection string == extraction string)
  - stop_markers (tool name stops at newline; Action Input stops before Observation)
  - malformed output -> Malformed (the loop turns this into a fed-back observation)
  - precedence (Final Answer wins over Action)
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from parser import parse, Action, FinalAnswer, Malformed  # noqa: E402


def test_multiline_final_answer_keeps_all_lines():
    out = parse("Thought: done\nFinal Answer: Raised 24 May.\nNow closed.")
    assert isinstance(out, FinalAnswer)
    assert out.answer == "Raised 24 May.\nNow closed."


def test_final_answer_without_trailing_space():
    out = parse("Thought: done\nFinal Answer:All good.")
    assert isinstance(out, FinalAnswer) and out.answer == "All good."


def test_pretty_printed_json_action():
    out = parse('Thought: x\nAction: get_claim_details\nAction Input: {\n  "claim_id": "12345"\n}')
    assert isinstance(out, Action)
    assert out.tool_name == "get_claim_details"
    assert out.args == {"claim_id": "12345"}


def test_happy_single_line_action():
    out = parse('Thought: x\nAction: get_claim_details\nAction Input: {"claim_id": "12345"}')
    assert isinstance(out, Action) and out.tool_name == "get_claim_details"


def test_hallucinated_observation_is_trimmed():
    out = parse('Thought: x\nAction: get_claim_details\nAction Input: {"claim_id": "12345"}\nObservation: MADE UP')
    assert isinstance(out, Action)
    assert out.args == {"claim_id": "12345"}  # the fabricated observation did not leak in


def test_malformed_json_returns_malformed():
    out = parse("Thought: x\nAction: get_claim_details\nAction Input: {claim_id: 12345,}")
    assert isinstance(out, Malformed)


def test_neither_marker_returns_malformed():
    out = parse("Thought: I am just thinking out loud.")
    assert isinstance(out, Malformed)


def test_precedence_final_answer_wins_over_action():
    """Both markers present -> Final Answer wins (bias away from side-effecting actions;
    the quality gate is the safety net for a premature answer)."""
    out = parse('Thought: x\nAction: get_claim_details\nAction Input: {"claim_id": "1"}\nFinal Answer: Done.')
    assert isinstance(out, FinalAnswer)
