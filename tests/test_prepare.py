from collections import deque

from codeagents.core.conversation import turn_context


def test_followup_hashes_large_tool_output_without_serializing_it(monkeypatch):
    cache = deque(maxlen=16)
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
    encode = turn_context._encode

    def encode_small_payload(value):
        encoded = encode(value)
        assert len(encoded) < len(large_output)
        return encoded

    monkeypatch.setattr(turn_context, "_encode", encode_small_payload)
    turn_context.replay_turn_notes(
        cache, previous, [*previous[:-1], contextualized], scope=scope, notes=("Recall", "Environment"),
    )

    followup = [
        *previous,
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Next question."},
    ]
    replayed = followup.copy()
    turn_context.replay_turn_notes(cache, followup, replayed, scope=scope, notes=("", ""))
    assert replayed == [*followup[:4], contextualized, *followup[5:]]
    assert followup[4] == previous[-1]

    edited = followup.copy()
    edited[3] = {**edited[3], "content": large_output[:-1] + "!"}
    replayed = edited.copy()
    turn_context.replay_turn_notes(cache, edited, replayed, scope=scope, notes=("", ""))
    assert replayed == edited
