"""ReAct output parser.

Given the raw text the model produced, classify it as:
  - a tool action  -> extract (tool_name, args)
  - a final answer -> extract the answer text
  - malformed      -> the model didn't follow the format

This is the plumbing a managed tool-use API (e.g. Bedrock Converse's structured `toolUse`
block) hides from you. Hand-rolling it means owning the format and the parsing robustness:
whole-text (multi-line-safe) marker extraction, consistent markers, and stop_markers so a
hallucinated `Observation:` can't leak into the parsed result.

Precedence when both markers appear: Final Answer wins (bias away from firing a side-effecting
tool on an ambiguous signal; the loop's quality gate is the safety net).
"""
from dataclasses import dataclass

import json

@dataclass
class Action:      tool_name: str; args: dict
@dataclass
class FinalAnswer: answer: str
@dataclass
class Malformed:   reason: str

ParsedStep = Action | FinalAnswer | Malformed

def parse(text: str) -> ParsedStep:
  is_final = has_marker(text, "Final Answer:")
  is_action = has_marker(text, "Action:")

  if is_final:
    return FinalAnswer(answer=section(text, "Final Answer:"))
  elif is_action:
    raw = section(text, "Action Input:", stop_markers=("Observation:",))
    if raw is None:
      return Malformed(reason="Action without Action Input")
    raw = raw.strip().removeprefix("```json").removesuffix("```").removesuffix("```").strip()
    try:
      args = json.loads(raw)
    except json.JSONDecodeError as e:
      return Malformed(f"Action Input invalid JSON: {e}")
    return Action(tool_name=section(text, "Action:", stop_markers=("\n",)), args=args)
  else:
    return Malformed(reason="No final answer or action found")

def has_marker(text: str, marker: str) -> bool:
  return any(line.strip().startswith(marker) for line in text.splitlines())

def section(text: str, marker: str, stop_markers: tuple[str, ...] = ()) -> str | None:
    """Return the value following `marker` (whole-text, multi-line), or None if absent.
    Trims the value at the earliest following stop_marker, if any."""
    if marker not in text:
        return None
    value = text.split(marker, 1)[1]
    cuts = [value.find(s) for s in stop_markers if value.find(s) != -1]
    if cuts:
        value = value[:min(cuts)]
    return value.strip()