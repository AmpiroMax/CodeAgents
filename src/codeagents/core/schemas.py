from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import AliasChoices, BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from codeagents.core.modes import PublicMode, normalize_mode


if TYPE_CHECKING:
    from codeagents.tools import ToolSpec


class ChatMeta(BaseModel):
    """Structured chat session metadata (stored inside Chat.meta dict)."""

    model_config = ConfigDict(extra="allow")

    mode: Annotated[PublicMode, BeforeValidator(normalize_mode)] = "agent"
    task: str = "general"
    workspace: str | None = None
    default_model: str | None = None
    mcp_servers_enabled: bool | None = None
    lsp_workspace_folders: list[str] = Field(default_factory=list)
    terminal_sessions: list[str] = Field(default_factory=list)


def function_parameters_from_json_schema(schema: dict[str, Any]) -> list[FunctionParameter]:
    """Map a JSON Schema object (MCP tool inputSchema) to OpenAI-style parameters."""
    props = schema.get("properties")
    if not isinstance(props, dict):
        return []
    required = set(schema.get("required") or []) if isinstance(schema.get("required"), list) else set()
    out: list[FunctionParameter] = []
    for pname, sub in props.items():
        if not isinstance(sub, dict):
            continue
        desc = str(sub.get("description", ""))
        sub_schema = {k: v for k, v in sub.items() if k != "description"}
        if "type" not in sub_schema:
            sub_schema["type"] = "string"
        out.append(
            FunctionParameter(
                name=str(pname),
                schema=sub_schema,
                description=desc,
                required=str(pname) in required,
            )
        )
    return out


def merge_chat_meta(raw: dict[str, Any] | None) -> ChatMeta:
    """Merge API-provided meta with defaults (unknown keys preserved via extra)."""
    if not raw:
        return ChatMeta()
    return ChatMeta.model_validate(raw)


def stable_hash(value: Any) -> str:
    raw = json.dumps(_dump(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class FunctionParameter(BaseModel):
    name: str
    schema_: dict[str, Any] = Field(default_factory=dict, alias="schema")
    description: str = ""
    required: bool = True

    model_config = ConfigDict(populate_by_name=True)


class FunctionSpec(BaseModel):
    name: str
    description: str = ""
    parameters: list[FunctionParameter] = Field(default_factory=list)

    @classmethod
    def from_tool(cls, tool: ToolSpec, extra: FunctionParameter | None = None) -> FunctionSpec:
        if tool.mcp_input_schema:
            params = function_parameters_from_json_schema(tool.mcp_input_schema)
        else:
            params = [
                FunctionParameter(name=p.name, schema=p.json_schema(), description=p.description, required=p.required)
                for p in tool.params
            ]
        if extra is not None:
            params.append(extra)
        return cls(name=tool.name, description=tool.description or "", parameters=params)

    def to_json_schema(self) -> dict[str, Any]:
        properties: dict[str, Any] = {}
        required: list[str] = []
        for parameter in self.parameters:
            properties[parameter.name] = {
                **parameter.schema_,
                "description": parameter.description,
            }
            if parameter.required:
                required.append(parameter.name)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }


class FunctionCall(BaseModel):
    id: str = ""
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = stable_hash({"name": self.name, "arguments": self.arguments})


class FileRef(BaseModel):
    path: str
    media_type: str | None = None
    content: str | None = None


class BaseContent(BaseModel):
    trainable: bool = False
    meta: dict[str, Any] | None = None

    def as_text(self) -> str:
        raise NotImplementedError


class TextContent(BaseContent):
    type: Literal["text"] = "text"
    text: str

    def as_text(self) -> str:
        return self.text


class ThinkingContent(BaseContent):
    type: Literal["thinking"] = "thinking"
    thinking: str

    def as_text(self) -> str:
        return self.thinking


class FunctionCallContent(BaseContent):
    type: Literal["function_call"] = "function_call"
    function_call: FunctionCall

    def as_text(self) -> str:
        return json.dumps(self.function_call.model_dump(), ensure_ascii=False)


class ThinkingFunctionCallContent(BaseContent):
    type: Literal["thinking_function_call"] = "thinking_function_call"
    function_call: FunctionCall

    def as_text(self) -> str:
        return json.dumps(self.function_call.model_dump(), ensure_ascii=False)


class FunctionContent(BaseContent):
    type: Literal["function"] = "function"
    function: str

    def as_text(self) -> str:
        return self.function


class ImageContent(BaseContent):
    type: Literal["image"] = "image"
    image: str

    def as_text(self) -> str:
        return self.image


class AudioContent(BaseContent):
    """A recording attached to a message.

    File-backed content (``path`` set) points at a 16 kHz mono WAV made by
    :func:`codeagents.core.audio.normalize_audio`: relative to the chat's
    ``attachments/`` folder (``base="chat"``, the default) or to the chat's
    workspace (``base="workspace"``, e.g. ``.codeagents/uploads/x.wav``).
    Provider adapters send it to models that can listen as ``input_audio``
    parts and as a text placeholder to the rest (``docs/audio.md``).

    Legacy content has only ``audio`` (inline text) and is still rendered as
    text; on file-backed content ``audio`` is an optional transcript.
    """

    type: Literal["audio"] = "audio"
    audio: str = ""
    path: str | None = None
    base: Literal["chat", "workspace"] | None = None
    attachment_id: str | None = None
    name: str | None = None
    duration_s: float | None = None
    mime: str | None = None

    def as_text(self) -> str:
        if not self.path:
            return self.audio
        name = self.name or self.path.replace("\\", "/").rsplit("/", 1)[-1]
        label = f"{name}, {self.duration_s:.1f} s" if self.duration_s else name
        text = f"[audio attachment: {label}]"
        return f"{text}\n{self.audio}" if self.audio else text


class VideoContent(BaseContent):
    type: Literal["video"] = "video"
    video: str

    def as_text(self) -> str:
        return self.video


class FileContent(BaseContent):
    type: Literal["file"] = "file"
    file: FileRef

    def as_text(self) -> str:
        return self.file.model_dump_json(exclude_none=True)


Content = Annotated[
    TextContent
    | ThinkingContent
    | FunctionCallContent
    | ThinkingFunctionCallContent
    | FunctionContent
    | ImageContent
    | AudioContent
    | VideoContent
    | FileContent,
    Field(discriminator="type"),
]


class BaseMessage(BaseModel):
    id: str = ""
    role: str
    content: list[Content]
    index: int = Field(default=0, validation_alias=AliasChoices("index", "message_index"))

    model_config = ConfigDict(populate_by_name=True)

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = stable_hash(
                {
                    "role": self.role,
                    "content": [item.model_dump(mode="json") for item in self.content],
                    "index": self.index,
                }
            )

    def text(self) -> str:
        return "\n".join(item.as_text() for item in self.content)

    def to_openai(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.text()}


class SystemMessage(BaseMessage):
    role: Literal["system"] = "system"
    content: list[TextContent | AudioContent | ImageContent]


class UserMessage(BaseMessage):
    role: Literal["user"] = "user"
    content: list[TextContent | ImageContent | AudioContent | VideoContent | FileContent]
    functions: list[str] | None = None
    thinking_functions: list[str] | None = None

    def to_openai(
        self, *, resolve_audio: Callable[[AudioContent], str | None] | None = None
    ) -> dict[str, Any]:
        """Plain text, or content parts when the message carries media.

        Each file-backed :class:`AudioContent` becomes an ``input_audio``
        *reference* part (no data, see :func:`codeagents.core.audio.audio_ref_part`)
        between the text parts, in content order. The provider adapter turns
        it into base64 WAV for models that can listen, or into a text
        placeholder. ``resolve_audio`` maps the content to an absolute path.
        """
        if not any(
            isinstance(item, AudioContent) and item.path
            or isinstance(item, ImageContent) and item.image.startswith(("data:image/", "https://", "http://"))
            for item in self.content
        ):
            return super().to_openai()
        from codeagents.core.audio import audio_ref_part

        parts: list[dict[str, Any]] = []
        texts: list[str] = []

        def _flush() -> None:
            text = "\n".join(texts)
            texts.clear()
            if text:
                parts.append({"type": "text", "text": text})

        for item in self.content:
            if isinstance(item, AudioContent) and item.path:
                _flush()
                parts.append(
                    audio_ref_part(
                        path=resolve_audio(item) if resolve_audio is not None else None,
                        name=item.name or item.path.replace("\\", "/").rsplit("/", 1)[-1],
                        duration_s=item.duration_s,
                        mime=item.mime,
                        transcript=item.audio,
                        # Set by PATCH /chats/{id}/messages/{index} (the user fixed it).
                        transcript_edited=bool((item.meta or {}).get("transcript_edited")),
                    )
                )
            elif isinstance(item, ImageContent) and item.image.startswith(("data:image/", "https://", "http://")):
                _flush()
                parts.append({"type": "image_url", "image_url": {"url": item.image}})
            else:
                texts.append(item.as_text())
        _flush()
        return {"role": "user", "content": parts}


class AssistantMessage(BaseMessage):
    role: Literal["assistant"] = "assistant"
    content: list[
        TextContent
        | FunctionCallContent
        | ThinkingContent
        | ThinkingFunctionCallContent
        | AudioContent
    ]
    model: str | None = None

    def to_openai(
        self, *, preserve_reasoning: bool = False, preserve_interrupted: bool = False,
    ) -> dict[str, Any]:
        # Mirror exactly what the agent loop appends in-flight
        # (``{"role": "assistant", "content"?, "tool_calls"?}``) so a replayed
        # history keeps the runtime's KV/prefix cache warm. Finished turns
        # omit reasoning and tool calls travel as structured ``tool_calls``.
        pieces: list[str] = []
        reasoning: list[str] = []
        for block in self.content:
            if isinstance(block, TextContent):
                pieces.append(block.text)
            elif isinstance(block, ThinkingContent):
                if preserve_reasoning:
                    reasoning.append(block.thinking)
                elif preserve_interrupted and (block.meta or {}).get("interrupted"):
                    pieces.append(f"\n[Partial reasoning]\n{block.thinking}\n[/Partial reasoning]\n")
        text = "".join(pieces)
        calls = [
            {
                "id": c.function_call.id,
                "type": "function",
                "function": {
                    "name": c.function_call.name,
                    "arguments": json.dumps(c.function_call.arguments, ensure_ascii=False),
                },
            }
            for c in self.content
            if isinstance(c, (FunctionCallContent, ThinkingFunctionCallContent))
        ]
        payload: dict[str, Any] = {"role": "assistant"}
        if reasoning:
            payload["reasoning_content"] = "".join(reasoning)
        if text or not calls:
            payload["content"] = text
        if calls:
            payload["tool_calls"] = calls
        return payload


def latest_assistant_reasoning(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep reasoning only on the last assistant entry of a request."""
    latest = next((i for i in range(len(messages) - 1, -1, -1)
                   if messages[i].get("role") == "assistant"), -1)
    keys = {"reasoning_content", "reasoning", "thinking"}
    out = messages.copy()
    for i, message in enumerate(messages[:latest]):
        if message.get("role") != "assistant":
            continue
        text = message.get("content")
        if isinstance(text, str) and "[Partial reasoning]" in text:
            visible = re.sub(r"\n\[Partial reasoning\]\n.*?\n\[/Partial reasoning\]\n", "", text, flags=re.S)
            if visible != text:
                message = {**message, "content": visible}
        if keys.intersection(message):
            message = {key: value for key, value in message.items() if key not in keys}
        out[i] = message
    return out


class FunctionMessage(BaseMessage):
    role: Literal["function"] = "function"
    content: list[FunctionContent | AudioContent | ImageContent]
    name: str | None = None
    function_call_id: str | None = None

    def to_openai(self) -> dict[str, Any]:
        role = "tool" if self.function_call_id else "function"
        payload: dict[str, Any] = {"role": role, "content": self.text()}
        if self.name:
            payload["name"] = self.name
        if self.function_call_id:
            payload["tool_call_id"] = self.function_call_id
        return payload


Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | FunctionMessage,
    Field(discriminator="role"),
]

# Replayed as the result of a tool call that never got one (the run was
# stopped or killed while the tool ran); strict providers reject a history
# with unanswered calls.
INTERRUPTED_TOOL_RESULT = "(no result: run interrupted)"


class Chat(BaseModel):
    id: str = ""
    messages: list[Message]
    meta: dict[str, Any] = Field(default_factory=dict)
    functions: list[FunctionSpec] | None = None

    @field_validator("meta")
    @classmethod
    def canonical_mode(cls, meta: dict[str, Any]) -> dict[str, Any]:
        if "mode" in meta:
            return {**meta, "mode": normalize_mode(meta["mode"])}
        return meta

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = stable_hash(
                {
                    "messages": [message.id for message in self.messages],
                    "functions": [item.model_dump(mode="json") for item in self.functions or []],
                }
            )

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        *,
        system: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> "Chat":
        messages: list[Message] = []
        index = 0
        if system:
            messages.append(
                SystemMessage(index=index, content=[TextContent(text=system)])
            )
            index += 1
        messages.append(UserMessage(index=index, content=[TextContent(text=prompt)]))
        return cls(messages=messages, meta=meta or {})

    def to_openai_messages(
        self, *, reasoning_model: str | None = None, latest_reasoning: bool = False,
    ) -> list[dict[str, Any]]:
        """Serialize for an OpenAI-compatible chat endpoint.

        Keeps the tool-call protocol valid for strict providers:

        * Tool results are re-linked to the preceding assistant's
          ``tool_calls`` by position when their stored ids disagree (older
          chats persisted hashed call ids), so every ``tool`` message points
          at a call the model actually made.
        * Call ids are unique: an empty id or one already used earlier in
          the chat (older chats hashed name+arguments, so a repeated
          identical call reused its id) gets a fresh positional id.
        * Every call is answered: calls left without a result (the run was
          cancelled or killed mid-tool) get a stub result before the next
          non-tool message and at the end of the list.
        """
        out: list[dict[str, Any]] = []
        pending: list[str] = []  # calls of the last assistant still unanswered
        aliases: dict[str, list[str]] = {}  # stored call id -> replayed ids
        seen: set[str] = set()
        latest = next((m for m in reversed(self.messages) if isinstance(m, AssistantMessage)), None)

        def _answer_pending() -> None:
            for call_id in pending:
                out.append(
                    {"role": "tool", "tool_call_id": call_id, "content": INTERRUPTED_TOOL_RESULT}
                )
            pending.clear()

        for position, message in enumerate(self.messages):
            if isinstance(message, FunctionMessage):
                stored = message.function_call_id or ""
                call_id = next((a for a in aliases.get(stored, ()) if a in pending), "")
                if not call_id and pending:
                    call_id = pending[0]
                if call_id:
                    pending.remove(call_id)
                else:
                    call_id = stored
                if call_id:
                    out.append({"role": "tool", "tool_call_id": call_id, "content": message.text()})
                else:
                    out.append(message.to_openai())
                continue
            _answer_pending()
            if isinstance(message, UserMessage):
                payload = message.to_openai(resolve_audio=self._resolve_audio)
            elif isinstance(message, AssistantMessage):
                payload = message.to_openai(
                    preserve_reasoning=message is latest and (
                        latest_reasoning or (reasoning_model is not None and message.model == reasoning_model)
                    ),
                    preserve_interrupted=message is latest,
                )
            else:
                payload = message.to_openai()
            if isinstance(message, AssistantMessage):
                aliases = {}
                for k, call in enumerate(payload.get("tool_calls", [])):
                    stored = call["id"]
                    if not stored or stored in seen:
                        fresh = f"call_m{position}_{k}"
                        n = 0
                        while fresh in seen:
                            n += 1
                            fresh = f"call_m{position}_{k}_{n}"
                        call["id"] = fresh
                    seen.add(call["id"])
                    pending.append(call["id"])
                    aliases.setdefault(stored, []).append(call["id"])
            out.append(payload)
        _answer_pending()
        return out

    def _resolve_audio(self, content: AudioContent) -> str | None:
        """Absolute path of a recording of this chat (None if not allowed)."""
        from codeagents.core.chat_attachments import resolve_audio_path

        workspace = (self.meta or {}).get("workspace")
        return resolve_audio_path(
            content,
            chat_id=self.id or None,
            workspace=workspace if isinstance(workspace, str) else None,
        )


class InferenceRequest(BaseModel):
    chat: Chat
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class InferenceResponse(BaseModel):
    chat_id: str
    model: str
    assistant: AssistantMessage
    elapsed_seconds: float
    raw: dict[str, Any] = Field(default_factory=dict)


class BatchInferenceRequest(BaseModel):
    requests: list[InferenceRequest]
    meta: dict[str, Any] = Field(default_factory=dict)


class BatchInferenceResponse(BaseModel):
    responses: list[InferenceResponse]


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_none=True)
    return value
