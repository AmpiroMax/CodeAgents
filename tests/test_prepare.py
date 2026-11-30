from collections import deque
from types import SimpleNamespace

from codeagents.core.loop import prepare


def test_followup_hashes_large_tool_output_without_serializing_it(monkeypatch):
    agent = SimpleNamespace(user_prompt_cache=deque(maxlen=16))
    scope = ("chat", "workspace", "agent", "provider", "model", "False")
    large_output = 'text with "quotes", \\slashes, and non-ASCII: пример\n' * 200
    previous = [
        {"role": "system", "content": "Instructions"},
        {"role": "user", "content": "Inspect."},
        {"role": "assistant", "tool_calls": [{"id": "read"}]},
        {"role": "tool", "tool_call_id": "read", "content": large_output},
        {"role": "user", "content": "Review the result."},
    ]
    contextualized = {**previous[-1], "content": "Recall\n\nReview the result.\n\nEnvironment"}
    original_hash = prepare.stable_hash

    def hash_small_payload(value):
        if isinstance(value[1], dict):
            assert len(value[1].get("content", "")) < len(large_output)
        return original_hash(value)

    monkeypatch.setattr(prepare, "stable_hash", hash_small_payload)
    prepare._replay_user_context(agent, previous, [*previous[:-1], contextualized], scope=scope)

    followup = [
        *previous,
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Next question."},
    ]
    replayed = followup.copy()
    prepare._replay_user_context(agent, followup, replayed, scope=scope)
    assert replayed == [*followup[:4], contextualized, *followup[5:]]
    assert followup[4] == previous[-1]

    edited = followup.copy()
    edited[3] = {**edited[3], "content": large_output[:-1] + "!"}
    replayed = edited.copy()
    prepare._replay_user_context(agent, edited, replayed, scope=scope)
    assert replayed == edited
