"""Run a stored user message again (Sessions API v2).

* ``POST /chats/{chat_id}/messages/{index}/rerun`` ``{mode?, model?, permission_level?}`` — drop
  everything after user message ``index`` and start a run for it again.
  ``202 {run_id, chat_id}`` like ``POST /chats/{id}/messages``.

Answers ``409 {error: "busy"}`` while a run is active and
``404 {error: "message_not_found"}`` for an unknown index.
"""

from __future__ import annotations

from http import HTTPStatus


def _message_index(raw: str) -> int:
    try:
        index = int(raw)
    except (TypeError, ValueError):
        raise ValueError("message index must be an integer") from None
    if index < 0:
        raise ValueError("message index must be >= 0")
    return index


class MessagesApiMixin:
    def _post_chat_message_rerun(self, chat_id: str, index: str) -> None:
        payload = self._payload  # type: ignore[attr-defined]
        mode = payload.get("mode")
        model = self._optional_string("model")  # type: ignore[attr-defined]
        if "permission_level" in payload and payload["permission_level"] is None:
            raise ValueError("unknown permission_level option")
        started = self._runs().start_run(  # type: ignore[attr-defined]
            chat_id, mode=mode, model=model or None, rerun_index=_message_index(index),
            permission_level=payload.get("permission_level"),
        )
        self._respond(started, status=HTTPStatus.ACCEPTED)  # type: ignore[attr-defined]


__all__ = ["MessagesApiMixin"]
