"""Automatic chat recall (Phase 2.A.3 — MemGPT-style auto memory).

Before each turn we semantically search prior messages of the same chat and,
if a chunk is similar enough to the latest user message, the caller prefixes
that message with retrieved context for the current model request.

Why automatic
-------------
The ``recall_chat`` tool is great when the model proactively remembers it
needs context, but in practice models often forget. Auto-recall fixes the
common failure mode "user said X 30 turns ago, now they say 'continue with
that'".

Design
------
- Triggered only after ``MIN_HISTORY`` turns (small chats fit fully).
- Top-k results are filtered by ``threshold`` (default 0.55). Anything
  below is treated as noise.
- Recall is *additive*: the existing ``messages`` list is left untouched
  during retrieval. Injection replaces the latest user entry in the request
  list without modifying the original message.
- All exceptions are swallowed - auto-recall must never break a turn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from codeagents.core.runtime.providers.registry import warm_embedding_runtime
from codeagents.core.text import message_content_text

if TYPE_CHECKING:
    from codeagents.core.config import AppConfig
    from codeagents.core.runtime.providers.registry import ProviderRegistry
    from codeagents.observability.audit import AuditLog

logger = logging.getLogger(__name__)


MIN_HISTORY = 6  # don't bother for short chats
DEFAULT_THRESHOLD = 0.55
DEFAULT_TOP_K = 3
PREVIEW_CHARS_PER_HIT = 320  # cap each hit's text


@dataclass
class AutoRecallResult:
    system_text: str  # rendered context ("" when empty)
    hit_count: int
    top_score: float
    estimate_chars: int  # quick proxy for tokens used by callers


def maybe_recall(
    *,
    chat_dir: Path | None,
    history_len: int,
    last_user_text: str,
    embedding_client: Any,
    embedding_model: str | None,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_THRESHOLD,
) -> AutoRecallResult:
    """Run auto-recall and return a ready-to-inject system block.

    ``embedding_client`` should expose ``.embed(texts, model=...)`` (matches
    ``OpenAICompatibleRuntime``). When the embedder is offline the underlying
    store falls back to lexical matching, so we can still provide *something*
    useful.
    """

    empty = AutoRecallResult(system_text="", hit_count=0, top_score=0.0, estimate_chars=0)

    if not last_user_text or not last_user_text.strip():
        return empty
    if history_len < MIN_HISTORY:
        return empty
    if chat_dir is None or not Path(chat_dir).is_dir():
        return empty

    try:
        from codeagents.rag.chat_embeddings import ChatEmbeddingStore

        store = ChatEmbeddingStore(Path(chat_dir))
        hits = store.recall(
            last_user_text,
            embedding_client=embedding_client,
            embedding_model=embedding_model,
            k=top_k,
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("auto_recall failed: %s", exc)
        return empty

    cutoff = min(threshold, 0.5) if embedding_client is None else threshold
    relevant = [h for h in hits if h.score >= cutoff]
    if not relevant:
        return empty

    lines: list[str] = [
        "[auto-recall] Earlier in this chat you may want to remember:",
    ]
    for hit in relevant:
        snippet = (hit.text or "").strip()
        if len(snippet) > PREVIEW_CHARS_PER_HIT:
            snippet = snippet[: PREVIEW_CHARS_PER_HIT - 1] + "\u2026"
        lines.append(
            f"- ({hit.role}, msg {hit.message_index}, score {hit.score:.2f}) {snippet}"
        )
    text = "\n".join(lines)

    return AutoRecallResult(
        system_text=text,
        hit_count=len(relevant),
        top_score=relevant[0].score,
        estimate_chars=len(text),
    )


def inject_auto_recall(
    messages: list[dict[str, Any]],
    *,
    chat_id: str | None,
    config: AppConfig,
    providers: ProviderRegistry | None,
    audit: AuditLog,
    chats_root: Path | None = None,
) -> None:
    """Prefix the latest user message in the request with recalled history."""
    last_user_idx = next(
        (i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"),
        None,
    )
    if last_user_idx is None:
        return
    last_user = message_content_text(messages[last_user_idx].get("content"))
    if not last_user.strip():
        return

    chat_id = (chat_id or "").strip()
    chat_dir: Path | None = None
    if chat_id:
        try:
            from codeagents.stores.chat import default_chats_dir, validate_chat_id

            chat_dir = (chats_root or default_chats_dir()) / validate_chat_id(chat_id)
        except Exception:
            chat_dir = None

    embedder = None
    if (
        len(messages) >= MIN_HISTORY
        and chat_dir is not None
        and (chat_dir / "embeddings.sqlite3").is_file()
    ):
        embedder = warm_embedding_runtime(config, providers)
    result = maybe_recall(
        chat_dir=chat_dir,
        history_len=len(messages),
        last_user_text=last_user,
        embedding_client=embedder,
        embedding_model=config.runtime.embedding_model or None,
    )
    if not result.system_text:
        return

    # NOTE: keep keys to {role, content} only - some OpenAI-compatible
    # backends reject unknown fields. Track auto-recall in the audit log
    # below rather than annotating the message itself.
    message = messages[last_user_idx]
    content = message["content"]
    if isinstance(content, list):
        content = [{"type": "text", "text": result.system_text}, *content]
    else:
        content = f"{result.system_text}\n\n{content}"
    messages[last_user_idx] = {**message, "content": content}
    try:
        audit.record(
            tool_name="auto_recall",
            permission="read_only",
            arguments={"hit_count": result.hit_count, "top_score": result.top_score},
            result_summary=f"injected {result.hit_count} hits ({result.estimate_chars} chars)",
            confirmation_required=False,
        )
    except Exception:
        pass

__all__ = ["AutoRecallResult", "maybe_recall", "inject_auto_recall", "MIN_HISTORY", "DEFAULT_THRESHOLD"]
