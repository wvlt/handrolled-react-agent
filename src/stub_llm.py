"""Deterministic, scripted stand-in for an LLM.

A deterministic stub lets you force the exact loop paths a real model won't reliably produce
on demand — clean terminate, cap-hit, repeated-call (no-progress), tool-error — with full
repeatability and zero cost. Swap a real model in last.

It is intentionally FORMAT-AGNOSTIC: it returns exactly the strings you script, so the ReAct
text format and parsing live in the loop/parser, not here. It knows nothing about Thought/Action.

Seam: the loop calls the model through a thin `generate(prompt) -> str` interface, so swapping
StubLLM for a real client later is a one-line change.
"""

from __future__ import annotations

from typing import Callable, List, Union

Response = Union[str, Callable[[str], str]]


class StubLLMExhausted(RuntimeError):
    """Raised when the loop asks for more responses than were scripted.

    In tests this is a useful tripwire: if your loop runs more iterations than you
    scripted for, it means a terminator failed to fire.
    """


class StubLLM:
    """Returns pre-seeded responses in order; records prompts for assertions.

    Args:
        responses: a list where each item is either a fixed string, or a callable
            that receives the prompt and returns a string (for dynamic scripting,
            e.g. echoing a tool result back).

    Example:
        llm = StubLLM([
            "Action: find_claims\\nAction Input: {\\"customer_phone_number\\": \\"0400...\\"}",
            "Final Answer: Your claim is approved-status PENDING.",
        ])
        out1 = llm.generate("...prompt...")  # -> first scripted string
        out2 = llm.generate("...prompt...")  # -> second
        assert llm.call_count == 2
    """

    def __init__(self, responses: List[Response]):
        self._responses: List[Response] = list(responses)
        self._cursor = 0
        self.prompts: List[str] = []  # every prompt the loop sent, in order

    def generate(self, prompt: str, **kwargs) -> str:
        # **kwargs (e.g. stop_sequences=[...]) are accepted and IGNORED here — they're
        # meant for real Bedrock. Your loop can pass them now so the seam matches later.
        self.prompts.append(prompt)
        if self._cursor >= len(self._responses):
            raise StubLLMExhausted(
                f"Loop requested response #{self._cursor + 1} but only "
                f"{len(self._responses)} were scripted. A terminator likely failed to fire."
            )
        item = self._responses[self._cursor]
        self._cursor += 1
        return item(prompt) if callable(item) else item

    # Convenience alias if your loop prefers calling the object directly.
    __call__ = generate

    @property
    def call_count(self) -> int:
        return len(self.prompts)

    @property
    def remaining(self) -> int:
        return len(self._responses) - self._cursor
