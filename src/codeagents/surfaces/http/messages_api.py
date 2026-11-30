"""Edit a stored user message and run it again (Sessions API v2).

* ``PATCH /chats/{chat_id}/messages/{index}`` ``{transcript, attachment_id?}``
  — correct the speech-to-text transcript of a voice message; the recording
  stays attached. ``200 {message}``.
* ``POST /chats/{chat_id}/messages/{index}/rerun`` ``{mode?, model?, permission_level?}`` — drop
  everything after user message ``index`` and start a run for it again (a
  corrected voice message, or «Повторить» after a stalled run).
  ``202 {run_id, chat_id}`` like ``POST /chats/{id}/messages``.

Both answer ``409 {error: "busy"}`` while a run is active and
``404 {error: "message_not_found"}`` for an unknown index. Logic:
:meth:`codeagents.surfaces.http.runs.RunManager.set_transcript` and
``start_run(rerun_index=…)``.
"""

from __future__ import annotations

from http import HTTPStatus

from codeagents.core.sessions import ChatBusyError
from codeagents.surfaces.http.runs import MessageNotFoundError


def _message_index(raw: str) -> int:
    try:
        index = int(raw)
    except (TypeError, ValueError):
        raise ValueError("message index must be an integer") from None
    if index < 0:
        raise ValueError("message index must be >= 0")
    return index


class MessagesApiMixin:
    def _patch_chat_message(self, chat_id: str, index: str) -> None:
        payload = self._payload  # type: ignore[attr-defined]
        transcript = payload.get("transcript")
        attachment_id = payload.get("attachment_id")
        if not isinstance(transcript, str) or not transcript.strip():
            raise ValueError("transcript must be a non-empty string")
        if attachment_id is not None and not isinstance(attachment_id, str):
            raise ValueError("attachment_id must be a string")
        try:
            message = self._runs().set_transcript(  # type: ignore[attr-defined]
                chat_id,
                _message_index(index),
                transcript,
                attachment_id=attachment_id or None,
            )
        except ChatBusyError:
            self._respond_error(HTTPStatus.CONFLICT, "busy")  # type: ignore[attr-defined]
            return
        except MessageNotFoundError:
            self._respond_error(HTTPStatus.NOT_FOUND, "message_not_found")  # type: ignore[attr-defined]
            return
        self._respond({"message": message.model_dump(mode="json", exclude_none=True)})  # type: ignore[attr-defined]

    def _post_chat_message_rerun(self, chat_id: str, index: str) -> None:
        payload = self._payload  # type: ignore[attr-defined]
        mode, model = payload.get("mode"), payload.get("model")
        if model is not None and not isinstance(model, str):
            raise ValueError("model must be a string")
        if "permission_level" in payload and payload["permission_level"] is None:
            raise ValueError("unknown permission_level option")
        try:
            started = self._runs().start_run(  # type: ignore[attr-defined]
                chat_id, mode=mode, model=model or None, rerun_index=_message_index(index),
                permission_level=payload.get("permission_level"),
            )
        except ChatBusyError:
            self._respond_error(HTTPStatus.CONFLICT, "busy")  # type: ignore[attr-defined]
            return
        except MessageNotFoundError:
            self._respond_error(HTTPStatus.NOT_FOUND, "message_not_found")  # type: ignore[attr-defined]
            return
        self._respond(started, status=HTTPStatus.ACCEPTED)  # type: ignore[attr-defined]


__all__ = ["MessagesApiMixin"]
