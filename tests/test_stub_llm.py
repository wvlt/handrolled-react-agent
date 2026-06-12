"""Tests for the stub LLM itself — and a worked example of scripting deterministic responses."""

import pytest

from stub_llm import StubLLM, StubLLMExhausted


def test_returns_scripted_responses_in_order(make_llm):
    llm = make_llm(["one", "two"])
    assert llm.generate("p1") == "one"
    assert llm.generate("p2") == "two"
    assert llm.call_count == 2
    assert llm.prompts == ["p1", "p2"]


def test_supports_callable_responses(make_llm):
    llm = make_llm([lambda prompt: f"echo:{prompt}"])
    assert llm.generate("hello") == "echo:hello"


def test_raises_when_exhausted(make_llm):
    llm = make_llm(["only-one"])
    llm.generate("p")
    with pytest.raises(StubLLMExhausted):
        llm.generate("p")  # tripwire: loop ran longer than scripted


def test_callable_alias_matches_generate():
    llm = StubLLM(["x"])
    assert llm("p") == "x"
