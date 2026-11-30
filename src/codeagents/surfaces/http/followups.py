"""Snapshot a conversation for a parallel follow-up, with independent attachments."""

from __future__ import annotations

import json
import os
import shutil

from codeagents.core.chat_attachments import (
    AttachmentNotFoundError, attachment_file, chat_attachments_dir, load_attachment,
)
from codeagents.core.runtime.reasoning import CHAT_REASONING_KEY
from codeagents.core.schemas import AudioContent, Chat, FunctionCallContent, FunctionMessage, ThinkingFunctionCallContent
from codeagents.stores.chat import ChatStore
from codeagents.tools.vision import SHOW_IMAGE


def fork_chat(store: ChatStore, source: Chat, text: str, attachments: list[str]) -> Chat:
    # A snapshot may end mid tool turn. Only replay calls with matching results.
    answered = {m.function_call_id for m in source.messages if isinstance(m, FunctionMessage)}
    messages = []
    attachment_ids = set(attachments)
    image_ids = set()
    for msg in source.messages:
        if isinstance(msg, FunctionMessage) and msg.name == SHOW_IMAGE:
            try:
                result = json.loads(msg.text())
            except ValueError:
                result = None
            if isinstance(result, dict) and isinstance(result.get("attachment_id"), str):
                image_ids.add(result["attachment_id"])
        parts = [p for p in msg.content if not isinstance(p, (FunctionCallContent, ThinkingFunctionCallContent))
                 or p.function_call.id in answered]
        if parts:
            messages.append(msg.model_copy(update={"index": len(messages), "content": parts}))
        for part in parts:
            if isinstance(part, AudioContent) and part.attachment_id and part.base != "workspace":
                attachment_ids.add(part.attachment_id)
    meta = {k: source.meta[k] for k in ("project_id", "workspace", "cwd", "mode", "last_model", "task", "context_summary")
            if k in source.meta}
    # The active history snapshot can predate a reasoning preference change.
    reasoning = store.load(source.id).meta.get(CHAT_REASONING_KEY)
    if reasoning:
        meta[CHAT_REASONING_KEY] = reasoning
    meta["parent_chat_id"] = source.id
    child = store.create(title=f"↳ {text.strip()[:60] or 'Follow-up'}", meta=meta)
    try:
        origin = chat_attachments_dir(store.root, source.id)
        dest = chat_attachments_dir(store.root, child.id)
        for key in attachment_ids | image_ids:
            try:
                attachment = load_attachment(origin, key)
                paths = {attachment_file(origin, attachment)}
                kind = attachment.get("kind", "audio")
                if key in attachment_ids:
                    if kind != "audio":
                        raise ValueError("Only audio attachments can be submitted with a message.")
                    paths.add(attachment_file(origin, attachment, normalized=True))
                elif kind != "image":
                    continue
            except AttachmentNotFoundError:
                if key in attachment_ids:
                    raise
                continue
            dest.mkdir(parents=True, exist_ok=True)
            for path in paths:
                try:
                    os.link(path, dest / path.name)
                except OSError:
                    shutil.copy2(path, dest / path.name)
            shutil.copy2(origin / f"{key}.json", dest / f"{key}.json")
        child = child.model_copy(update={"messages": messages, "functions": source.functions})
        store.save(child)
        return child
    except BaseException:
        store.delete(child.id)
        raise
