"""pytest fixtures + import path. Run from the repo root with:  pytest"""

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stub_llm import StubLLM  # noqa: E402


@pytest.fixture
def make_llm():
    """Factory so each test can script its own deterministic model responses.

    Usage:
        def test_something(make_llm):
            llm = make_llm(["Action: ...", "Final Answer: ..."])
    """
    def _factory(responses):
        return StubLLM(responses)

    return _factory
