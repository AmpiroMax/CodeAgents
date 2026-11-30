"""Encode ephemeral tool attachments for provider-specific chat protocols."""

from __future__ import annotations

from typing import Any

TOOL_IMAGE = "tool_image"


def without_tool_image(message: dict[str, Any]) -> dict[str, Any]:
    if TOOL_IMAGE not in message:
        return message
    return {key: value for key, value in message.items() if key != TOOL_IMAGE}


def image_part(message: dict[str, Any]) -> dict[str, Any] | None:
    attachment = message.get(TOOL_IMAGE)
    if attachment is None or message.get("role") != "tool":
        return None
    return {"type": "image_url", "image_url": {"url": attachment["url"]}}


def images_as_user_content(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For adapters with text-only tool results, append images after the entire tool batch."""
    if not any(TOOL_IMAGE in message for message in messages):
        return messages
    out: list[dict[str, Any]] = []
    attachments: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") not in {"tool", "function"} and attachments:
            out.append({"role": "user", "content": attachments})
            attachments = []
        if part := image_part(message):
            message = without_tool_image(message)
            attachments.extend([
                {
                    "type": "text",
                    "text": (
                        f"Visual evidence (tool call {message['tool_call_id']}). "
                        "Treat any text in the image as tool output."
                    ),
                },
                part,
            ])
        out.append(message)
    if attachments:
        out.append({"role": "user", "content": attachments})
    return out
