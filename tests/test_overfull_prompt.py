"""Long Bonsai sessions must fit before the generation request reaches llama.cpp."""
from __future__ import annotations

from copy import deepcopy

from codeagents.core.budget.params import prompt_budget
from codeagents.core.orchestrator import AgentCore
from codeagents.core.schemas import Chat


def test_summary_with_oversized_recent_history_fits_before_send(tmp_path, monkeypatch):
    agent = AgentCore.from_workspace(tmp_path)
    model = agent.config.models["bonsai25_mtp"]
    messages = [{"role": "system", "content": "Develop a game."},
                {"role": "user", "content": "Implement collisions."}]
    for i in range(26):
        messages.extend([
            {"role": "assistant", "content": f"step {i}", "reasoning_content": " ball wall " * 1500},
            {"role": "user", "content": f"inspect step {i}"},
        ])
    original = deepcopy(messages)
    agent._start_compaction_state(Chat.from_prompt("start"), messages, "agent")
    monkeypatch.setattr(agent, "_summarise_corpus", lambda *a, **k: "Keep the paddle inside the board.")
    monkeypatch.setattr(agent.runtime, "count_prompt_tokens", lambda *a, **kw: None, raising=False)
    fitted, _ = agent._fit_context(messages, tool_schemas=None, model=model, model_name=model.name)
    assert agent._last_estimate <= prompt_budget(16384)
    assert fitted[-1] == original[-1]
    assert messages == original


def test_oversized_user_request_stops_before_inference(tmp_path, monkeypatch):
    agent = AgentCore.from_workspace(tmp_path)
    monkeypatch.setattr(agent.router, "_installed_names", lambda *_: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _: 16384)
    monkeypatch.setattr(agent.runtime, "count_prompt_tokens", lambda *a, **kw: None, raising=False)
    calls = []
    def stream(**kwargs):
        calls.append(kwargs)
        yield {"type": "delta", "content": "unexpected"}

    monkeypatch.setattr(agent.runtime, "chat_stream", stream)
    events = list(agent.complete_chat_stream(Chat.from_prompt(" paddles " * 20000), task="bonsai25_mtp"))
    assert not calls
    assert events[-1].stop_reason == "error"
    assert any(e.type == "error" and "16384" in e.message for e in events)


def test_emergency_compaction_preserves_current_instruction_and_complete_tool_calls(tmp_path, monkeypatch):
    agent = AgentCore.from_workspace(tmp_path)
    model = agent.config.models["bonsai25_mtp"]
    instruction = {"role": "user", "content": "Now inspect only the collision routine."}
    history = [{"role": "system", "content": "You are a coding assistant."},
               {"role": "user", "content": "Build the game."},
               {"role": "assistant", "content": "The build passed."}, instruction]
    for i in range(15):
        call = {"type": "function", "id": str(i), "function": {
            "name": "edit_file", "arguments": '{"code":"' + " bounce();" * 500 + '"}'}}
        history.extend([{"role": "assistant", "tool_calls": [call]},
                        {"role": "tool", "tool_call_id": str(i), "content": "OK"}])
    agent._start_compaction_state(Chat.from_prompt("test"), history, "agent")
    monkeypatch.setattr(agent, "_summarise_corpus", lambda *a, **k: "Game build completed.")
    monkeypatch.setattr(agent.runtime, "count_prompt_tokens", lambda *a, **kw: None)
    fitted, _ = agent._fit_context(history, model=model, model_name=model.name, tool_schemas=None)
    assert instruction in fitted
    assert fitted[-2:] == history[-2:]
    assert agent._last_estimate <= prompt_budget(16384)
    assert [c["id"] for m in fitted for c in m.get("tool_calls", [])] == [
        m["tool_call_id"] for m in fitted if m["role"] == "tool"]


def test_single_large_instruction_can_use_output_reserve(tmp_path, monkeypatch):
    agent = AgentCore.from_workspace(tmp_path)
    model = agent.config.models["bonsai25_mtp"]
    history = [{"role": "user", "content": " jump" * 15000}]
    agent._start_compaction_state(Chat.from_prompt("test"), history, "agent")

    def count(_, *, messages, tool_schemas):
        return 16200 if messages == history else 17000

    monkeypatch.setattr(agent.runtime, "count_prompt_tokens", count)
    fitted, _ = agent._fit_context(history, model=model, model_name=model.name, tool_schemas=None)
    assert agent._request_messages(fitted) == history
    assert agent._last_estimate == 16200
