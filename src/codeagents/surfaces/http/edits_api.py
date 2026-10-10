"""Accept / reject the agent's file edits from the GUI's diff cards.

* ``GET  /chats/{chat_id}/edits[?ids=a,b]`` — status of edits in the chat's
  workspace (``pending`` / ``accepted`` / ``rejected`` / ``unknown``);
* ``POST /chats/{chat_id}/edits/{edit_id}/accept``;
* ``POST /chats/{chat_id}/edits/{edit_id}/reject`` — reverts the file, or
  ``409 edit_conflict`` with the reason when it changed since the edit.

The workspace is the chat's (its project's root), so a card can only touch
files of the project it belongs to. Logic: :mod:`codeagents.core.pending_edits`.
"""

from __future__ import annotations

from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit

from codeagents.core.pending_edits import (
    EditConflict,
    EditNotFound,
    decide,
    list_edits,
    validate_edit_id,
)


class EditsApiMixin:
    def _get_chat_edits(self, chat_id: str) -> None:
        root = self._runs().workspace_for_chat(chat_id)  # type: ignore[attr-defined]
        raw = (parse_qs(urlsplit(self.path).query).get("ids") or [""])[0]  # type: ignore[attr-defined]
        ids = [validate_edit_id(part) for part in raw.split(",") if part.strip()] if raw else None
        if ids is not None and len(ids) > 500:
            raise ValueError("too many ids")
        self._respond({"edits": list_edits(root, ids)})  # type: ignore[attr-defined]

    def _post_chat_edit_accept(self, chat_id: str, edit_id: str) -> None:
        self._decide_edit(chat_id, edit_id, "accept")

    def _post_chat_edit_reject(self, chat_id: str, edit_id: str) -> None:
        self._decide_edit(chat_id, edit_id, "reject")

    def _decide_edit(self, chat_id: str, edit_id: str, decision: str) -> None:
        root = self._runs().workspace_for_chat(chat_id)  # type: ignore[attr-defined]
        try:
            row = decide(root, validate_edit_id(edit_id), decision)
        except EditNotFound:
            self._respond_coded(  # type: ignore[attr-defined]
                HTTPStatus.NOT_FOUND,
                "edit_not_found",
                "This edit is no longer pending (it was cleaned up or never existed).",
            )
            return
        except EditConflict as exc:
            self._respond_coded(HTTPStatus.CONFLICT, "edit_conflict", str(exc))  # type: ignore[attr-defined]
            return
        self._respond({"edit": row})  # type: ignore[attr-defined]


__all__ = ["EditsApiMixin"]
