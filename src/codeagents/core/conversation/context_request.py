"""Turn-local context preparation and the warm history it can restore."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codeagents.core.conversation.compaction import FittedHistory, history_pointer, render_compacted_prompt
from codeagents.core.conversation.summarisation import is_summary_block
from codeagents.core.runtime.providers.base import reasoning_text
from codeagents.core.runtime.reasoning import OLLAMA_PREVIOUS_REASONING
from codeagents.core.schemas import latest_assistant_reasoning
from codeagents.observability.prompt_metrics import PromptPart, describe_prompt


Message = dict[str, Any]


@dataclass
class RequestContext:
    saved_summary: dict[str, Any] | None = None
    resuming_interruption: bool = False
    steering_cancelled_run: bool = False
    start_fit_pending: bool = False
    full_fit_history: list[Message] | None = None
    fit_retained_count: int = 0
    # Fit candidates are local until the loop actually dispatches one.
    last_fit: FittedHistory | None = None
    pending_fit: tuple[list[Message], FittedHistory] | None = None
    last_sent: tuple[str | None, bytes, list[PromptPart]] | None = None
    active_summary: dict[str, Any] | None = None
    history_evidence: Path | None = None
    history_sources: dict[int, tuple[Message, Message]] = field(default_factory=dict)
    restore_latest_reasoning: bool = False
    keep_tool_reasoning: bool = False
    ollama_previous_reasoning: tuple[Path | None, Message, Message, Message] | None = None
    pruned_tool_digest: str = ""
    latest_instruction: Message | None = None
    summary_attempted: bool = False
    summary_checkpoint: dict[str, Any] | None = None
    compacted: bool = False
    turn_goal_note: str = ""
    turn_mode: str = "agent"
    original_request: str = ""

    def record_provider_prompt(
        self, chat_id: str | None, scope: bytes, parts: list[PromptPart],
    ) -> tuple[dict[str, int], dict[str, int]]:
        # The adapter reports its final payload, after provider-specific rendering.
        previous = self.last_sent
        same_chat = previous is not None and previous[0] == chat_id
        comparable = previous is not None and previous[:2] == (chat_id, scope)
        breakdown, change = describe_prompt(parts, previous[2] if comparable else None)
        if same_chat and not comparable:
            change["prefix_scope_changed"] = 1
        self.last_sent = chat_id, scope, parts
        return breakdown, change

    def begin_fit(self, messages: list[Message]) -> tuple[bool, bool]:
        first, interrupted = self.start_fit_pending, self.resuming_interruption
        self.start_fit_pending = self.resuming_interruption = False
        if first:
            self.full_fit_history = messages.copy()
            self.fit_retained_count = 0
        elif self.full_fit_history is not None:
            self.full_fit_history.extend(messages[self.fit_retained_count:])
        return first, interrupted

    def restore(
        self, messages: list[Message], *, scope: tuple[Any, ...], budget: int,
        start_target: int, interrupted: bool,
    ) -> tuple[list[Message], bool, bool]:
        prior = self.last_fit
        if prior is None or not (
            interrupted or (
                prior.evidence is not None and self.saved_summary == prior.summary
                and (prior.summary is not None or budget > start_target)
            )
        ):
            return messages, False, False
        extended = prior.extend(messages, scope=scope, source=self.source)
        if extended is None:
            return messages, False, False
        self.compacted = prior.evidence is not None
        self.history_evidence = prior.evidence
        self.active_summary = prior.summary
        self.turn_goal_note = prior.goal
        self.pruned_tool_digest = prior.tool_digest
        self.history_sources.update(prior.sources)
        reused_summary = prior.summary is not None and self.saved_summary == prior.summary
        if reused_summary:
            self.saved_summary = None
        return extended, True, reused_summary

    def stage_fit(self, messages: list[Message], scope: tuple[Any, ...]) -> None:
        self.fit_retained_count = len(messages)
        history = self.full_fit_history
        self.pending_fit = None if history is None else (
            messages,
            FittedHistory(
                scope=scope, source=history, retained=messages.copy(),
                evidence=self.history_evidence, summary=self.active_summary, goal=self.turn_goal_note,
                sources=self.history_sources.copy(), end=len(history), tool_digest=self.pruned_tool_digest,
            ),
        )

    def mark_dispatched(self, messages: list[Message]) -> None:
        # An overflow retry may fit a candidate and then reject it without
        # calling the runtime. Only a dispatched fit is eligible for reuse.
        pending = self.pending_fit
        if pending is not None and pending[0] is messages:
            self.last_fit = pending[1]
            self.pending_fit = None

    def source(self, message: Message) -> Message:
        return self.history_sources.get(id(message), (message, message))[1]

    def render(
        self, messages: list[dict[str, Any]], *, remember_previous_reasoning: str | None = None,
    ) -> list[dict[str, Any]]:
        """Render evidence and the pinned task without modifying retained messages."""
        evidence = history_pointer(self.history_evidence) if self.history_evidence else ""
        more_evidence = ""
        summary_evidence = (self.active_summary or {}).get("evidence")
        if (evidence and self.summary_checkpoint is None and isinstance(summary_evidence, str)
                and summary_evidence != str(self.history_evidence)
                and any(is_summary_block(message) for message in messages)):
            # Keep the saved synopsis and its original evidence as one stable
            # prefix. Later pruning has its own archive head after the reminder.
            more_evidence = evidence
            evidence = history_pointer(Path(summary_evidence))
        note = "\n\n".join(filter(None, (evidence, self.pruned_tool_digest, self.turn_goal_note, more_evidence)))
        rendered = render_compacted_prompt(messages, note)
        request = latest_assistant_reasoning(rendered)
        previous = self.ollama_previous_reasoning
        if not self.restore_latest_reasoning and previous is None:
            return request
        # Native Qwen templates render each assistant's reasoning during the
        # current tool chain. Keep its previously sent prefix until compaction.
        last_user = next((i for i in range(len(rendered) - 1, -1, -1)
                          if rendered[i].get("role") == "user"), -1)
        if previous is not None:
            archive, user, assistant, snapshot = previous
            if archive == self.history_evidence and last_user >= 0 and rendered[last_user] is user:
                for i in range(last_user - 1, -1, -1):
                    if rendered[i] is assistant:
                        request[i] = snapshot.copy()
                        break
        if not self.restore_latest_reasoning:
            return request
        latest = True
        for i in range(len(rendered) - 1, -1, -1):
            message = rendered[i]
            if message.get("role") != "assistant":
                continue
            if not latest and (not self.keep_tool_reasoning or i <= last_user):
                break
            if latest or message.get("tool_calls"):
                reasoning = reasoning_text(message) or reasoning_text(self.source(message))
                if reasoning and not reasoning_text(request[i]):
                    request[i] = {**request[i], "reasoning_content": reasoning}
            if remember_previous_reasoning and latest and i < last_user and reasoning_text(request[i]):
                snapshot = {**request[i], OLLAMA_PREVIOUS_REASONING: remember_previous_reasoning}
                self.ollama_previous_reasoning = (self.history_evidence, rendered[last_user], message, snapshot)
            latest = False
        return request
