from unittest.mock import Mock

import pytest

from codeagents.core.budget import token_counter
from codeagents.core.conversation.summarisation import KEEP_TAIL, summary_prompt
from codeagents.core.orchestrator import AgentCore


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", str(tmp_path / "chats"))
    monkeypatch.setattr(token_counter, "_tiktoken", None)
    agent = AgentCore.from_workspace(tmp_path)
    monkeypatch.setattr(agent.runtime, "chat_stream", Mock(return_value=[
        {"type": "delta", "content": "complete summary"}, {"type": "done"},
    ]))
    return agent


@pytest.mark.parametrize("window", [2048, 8192])
def test_full_prompt_and_explicit_output_cap_fit_together(agent, window):
    model = agent.router.for_task("general")
    budget = agent.token_budget
    budget.observe_context_window(model.name, window)
    for _ in range(token_counter.MIN_CALIBRATION_SAMPLES):
        budget.record(model=model.name, predicted=100, actual=150)
    corpus = "earlier turn " * 160
    messages = [
        {"role": "system", "content": summary_prompt("code", 400)},
        {"role": "user", "content": corpus},
    ]
    prompt_tokens = budget.estimate(model=model.name, messages=messages)

    assert agent._summarise_corpus(corpus, model=model) == "complete summary"
    request = agent.runtime.chat_stream.call_args.kwargs
    assert request["messages"] == messages
    assert request["reasoning_effort"] == "none"
    assert request["max_tokens"] == min(2 * 400 + 512, window - window // 20 - prompt_tokens)


def test_oversized_corpus_saves_local_checkpoint_without_inference(agent):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 2048)
    goal = {"role": "user", "content": "original task"}
    old_turn = {"role": "assistant", "content": "older facts " * 1000}
    tail = [{"role": "user", "content": f"recent {i}"} for i in range(KEEP_TAIL)]

    fitted, _ = agent._fit_context(
        [goal, old_turn, *tail], tool_schemas=None, model=model, model_name=model.name,
    )

    agent.runtime.chat_stream.assert_not_called()
    assert fitted[0] == goal and fitted[2:] == tail
    assert fitted[1]["content"].startswith("[summary v1] Steps taken and observed results\n- [assistant] older facts")
    assert agent.context_summary_meta["text"] == fitted[1]["content"]


@pytest.mark.parametrize("ending", [[], [{"type": "error", "code": "output_limit"}, {"type": "done"}]])
def test_incomplete_stream_discards_partial_summary(agent, ending):
    model = agent.router.for_task("general")
    agent.token_budget.observe_context_window(model.name, 8192)
    agent.runtime.chat_stream.return_value = [{"type": "delta", "content": "partial"}, *ending]
    assert agent._summarise_corpus("earlier turn", model=model) == ""
    agent.runtime.chat_stream.assert_called_once()
