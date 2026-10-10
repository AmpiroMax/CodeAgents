"""The agent loop behind :meth:`AgentCore.complete_chat_stream`.

Helpers that belong to the loop itself (the stall watchdog, tool calls
written as text, replayed call arguments). The policies the loop applies
(compaction, loop guard, tool repair) live in
:mod:`codeagents.core.conversation`.
"""
