"""Which model answers a request.

* :meth:`ModelRouter.for_task` — a fixed label, a profile key or a model name
  → a profile (no I/O).
* :meth:`ModelRouter.route` — the full decision for one chat turn: an explicit
  choice wins; ``"auto"`` picks a profile from the mode, the attachments and
  the text (:mod:`.autoroute`), asks the ``[routing].classifier`` model only
  when the rules have no verdict, and swaps a model that is not installed for
  an installed fallback. The returned :class:`RouteDecision` says why, so the
  run can show it.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from typing import Any

from codeagents.core.modes import normalize_mode
from codeagents.core.config import AppConfig, ModelProfile, split_provider_prefix
from codeagents.core.runtime.autoroute import (
    CLASSIFIER_PROMPT,
    classify_text,
    latest_turn,
    parse_classifier_answer,
)
from codeagents.core.runtime.reasoning import CHAT_REASONING_KEY

AUTO = "auto"
AUTO_ALIASES = frozenset({"auto", "router", "default (router decides)"})
# Profiles that are not chat models: never picked by "auto" or as a fallback.
UTILITY_ROLES = frozenset({"fim", "autocomplete", "embedding", "embeddings", "titles"})
# Auto-route labels → profile keys (first configured one wins).
ROUTE_PROFILES: dict[str, tuple[str, ...]] = {
    "code": ("code",),
    "maintenance": ("maintenance", "code"),
    "general": ("general",),
    "reasoning": ("reasoning",),
    "fast": ("fast", "titles"),
    "vision": ("vision",),
}
# How long an installed-models listing is trusted (seconds).
INSTALLED_TTL = 30.0
INSTALLED_RETRY_TTL = 5.0


@dataclass(frozen=True)
class RouteDecision:
    profile: ModelProfile
    requested: str = ""
    # Auto-route label ("code", "general", "vision", "plan", ...); "" = explicit.
    route: str = ""
    reason: str = ""
    auto: bool = False
    # Model that was chosen first but is not installed.
    fallback_from: str = ""

    def event_fields(self) -> dict[str, Any]:
        """Extra ``model_info`` fields; empty for a plain explicit choice."""
        if not self.auto and not self.fallback_from and not self.route:
            return {}
        fields: dict[str, Any] = {"profile": self.profile.key, "reason": self.reason}
        if self.auto:
            fields["auto"] = True
        if self.route:
            fields["route"] = self.route
        return fields


class ModelRouter:
    def __init__(self, config: AppConfig, runtime: Any | None = None) -> None:
        self.config = config
        # Used for installed-model checks, the classifier and audio routing.
        self.runtime = runtime
        self._installed: dict[str, tuple[float, set[str] | None]] = {}
        self._installed_lock = threading.Lock()

    # ── label / key / name → profile ────────────────────────────────────

    def for_task(self, task: str | None) -> ModelProfile:
        if task in {None, "", "chat", "general"} or task in AUTO_ALIASES:
            return self.config.model(self._default_key("general"))
        if task in {"code", "coding", "edit"}:
            return self.config.model("code")
        if task in {"fast", "small", "code_fast"} and task not in self.config.models:
            return self.config.model(self._first_key("fast", "code_fast", "general"))
        if task in {"autocomplete", "fim"} and task not in self.config.models:
            return self.config.model(self._first_key("fim", "code_fast", "fast", "general"))
        if task in {"reason", "reasoning", "hard"}:
            return self.config.model("reasoning")
        if task in self.config.models:
            return self.config.model(task)
        base = self.config.model(self.config.runtime.default_model)
        # "<provider>/<model>" (e.g. "openrouter/meta/muse-spark-1.3"): split on
        # the first slash only when the prefix is a configured provider id.
        provider, name = split_provider_prefix(task, self.config.provider_ids())
        if provider is not None:
            default_id = self.config.runtime.default_provider
            for profile in self.config.models.values():
                if profile.name == name and (profile.provider or default_id) == provider:
                    return profile
            return ModelProfile(
                key=task,
                name=name,
                role=base.role,
                context_tokens=base.context_tokens,
                temperature=base.temperature,
                notes=f"Direct model via provider '{provider}': {name}",
                provider=provider,
                caps=self._declared_caps(name),
            )
        # A profile's runtime name pinned to a non-default provider (the GUI
        # may send the name instead of the profile key).
        for profile in self.config.models.values():
            if profile.name == task and profile.provider:
                return profile
        # The runtime name of a default-provider profile: its settings
        # (thinking level, fallbacks) come along. First profile in config
        # order wins when several share a model (code before reasoning).
        default_id = self.config.runtime.default_provider
        for profile in self.config.models.values():
            if profile.name == task and (profile.provider or default_id) == default_id:
                return profile
        # Direct Ollama model name (e.g. "qwen2.5:14b", "llama3:8b").
        # Build an ad-hoc profile so any installed model can be used.
        return ModelProfile(
            key=task,
            name=task,
            role=base.role,
            context_tokens=base.context_tokens,
            temperature=base.temperature,
            notes=f"Direct Ollama model: {task}",
            caps=self._declared_caps(task),
        )

    def _declared_caps(self, name: str) -> tuple[str, ...]:
        """``caps`` of a configured profile with this runtime name (the GUI
        may send the name instead of the profile key)."""
        for profile in self.config.models.values():
            if profile.name == name and profile.caps:
                return profile.caps
        return ()

    def _first_key(self, *keys: str) -> str:
        for key in keys:
            if key in self.config.models:
                return key
        return self.config.runtime.default_model

    def _default_key(self, preferred: str) -> str:
        return preferred if preferred in self.config.models else self.config.runtime.default_model

    # ── one chat turn ───────────────────────────────────────────────────

    def route(self, task: str | None, *, chat: Any = None, mode: str | None = None) -> RouteDecision:
        """The model for a chat turn and why (see the module doc)."""
        requested = (task or "").strip()
        if mode is None:
            mode = str(((getattr(chat, "meta", None) or {}).get("mode")) or "agent")
        mode = normalize_mode(mode)
        is_auto = requested.lower() in AUTO_ALIASES
        if not is_auto:
            profile = self.for_task(requested or None)
            if mode == "plan" and not requested and self.config.routing.plan_model:
                return self._with_fallback(self._plan_decision(requested), auto=False)
            decision = self._with_fallback(RouteDecision(profile=profile, requested=requested), auto=False)
            meta = getattr(chat, "meta", None) or {}
            preferences = meta.get(CHAT_REASONING_KEY)
            if requested and not decision.fallback_from and isinstance(preferences, dict):
                effort = preferences.get(profile.key)
                reasoning_options = getattr(self.runtime, "reasoning_options", None)
                if isinstance(effort, str) and reasoning_options and effort in reasoning_options(profile).choices():
                    decision = replace(decision, profile=replace(profile, reasoning_effort=effort))
            return decision
        return self._with_fallback(self._auto(chat, mode=mode, requested=requested), auto=True)

    def _plan_decision(self, requested: str) -> RouteDecision:
        plan = self.config.routing.plan_model
        return RouteDecision(
            profile=self.for_task(plan),
            requested=requested,
            route="plan",
            reason=f"plan mode → plan_model ({plan})",
            auto=requested.lower() in AUTO_ALIASES,
        )

    def _auto(self, chat: Any, *, mode: str, requested: str) -> RouteDecision:
        def decide(label: str, reason: str) -> RouteDecision:
            return RouteDecision(
                profile=self._profile_for_label(label),
                requested=requested,
                route=label,
                reason=reason,
                auto=True,
            )

        turn = latest_turn(chat) if chat is not None else latest_turn(None)
        if turn.images:
            return decide("vision", "image attached")
        if turn.untranscribed and not turn.text:
            listener = self._audio_profile()
            if listener is not None:
                return RouteDecision(
                    profile=listener,
                    requested=requested,
                    route="audio",
                    reason="voice message without a transcript → a model that can listen",
                    auto=True,
                )
        if mode == "plan" and self.config.routing.plan_model:
            return self._plan_decision(requested)
        voice = " (voice transcript)" if turn.recordings and turn.text else ""
        verdict = classify_text(turn.text, first_turn=not turn.previous_model)
        if verdict.label is not None:
            return decide(verdict.label, verdict.reason + voice)
        previous = self.for_task(turn.previous_model) if turn.previous_model else None
        # Small talk and the planner never hold a conversation: re-decide.
        sticky = (
            previous is not None
            and previous.key not in ROUTE_PROFILES["fast"]
            and self.config.provider_for(previous).kind != "llama_activations"
            and not self._is_planner(previous, mode)
        )
        if previous is not None and sticky:
            return RouteDecision(
                profile=previous,
                requested=requested,
                route="follow-up",
                reason=f"follow-up: stays on {previous.name}",
                auto=True,
            )
        label = self._classify(turn.text)
        if label is not None:
            return decide(label, f"classified by {self._classifier_profile().name}" + voice)
        label = "code" if mode == "agent" else "general"
        return decide(label, f"no clear signal; {mode} mode default" + voice)

    def _is_planner(self, profile: ModelProfile, mode: str) -> bool:
        """The plan_model answered the previous (plan) turn: outside plan mode
        a follow-up must not stay on it — Build runs on the local models."""
        plan = self.config.routing.plan_model
        if not plan or mode == "plan":
            return False
        planner = self.for_task(plan)
        return (planner.name, planner.provider) == (profile.name, profile.provider)

    def _profile_for_label(self, label: str) -> ModelProfile:
        for key in ROUTE_PROFILES.get(label, (label,)):
            if key in self.config.models:
                return self.config.model(key)
        return self.config.model(self._default_key("general"))

    def _audio_profile(self) -> ModelProfile | None:
        if self.runtime is None:
            return None
        from codeagents.core.audio import pick_audio_model

        try:
            profile, _ = pick_audio_model(config=self.config, runtime=self.runtime, router=self)
        except Exception:
            return None
        return profile

    # ── classifier ──────────────────────────────────────────────────────

    def _classifier_profile(self) -> ModelProfile:
        return self.for_task(self.config.routing.classifier)

    def _classify(self, text: str) -> str | None:
        """Ask the ``[routing].classifier`` model for a label within the timeout."""
        key = self.config.routing.classifier
        if not key or not text.strip() or self.runtime is None:
            return None
        profile = self._classifier_profile()
        if self._available(profile) is False:
            return None
        from codeagents.core.schemas import Chat, SystemMessage, TextContent, UserMessage

        chat = Chat(
            messages=[
                SystemMessage(index=0, content=[TextContent(text=CLASSIFIER_PROMPT)]),
                UserMessage(index=1, content=[TextContent(text=text[:2000])]),
            ],
            meta={"task": "route", "mode": "ask"},
        )
        result: dict[str, str] = {}

        def _call() -> None:
            try:
                result["answer"] = self.runtime.chat(
                    model=profile, chat=chat, reasoning_effort="none"
                )
            except Exception:
                pass

        worker = threading.Thread(target=_call, name="route-classifier", daemon=True)
        worker.start()
        worker.join(self.config.routing.classifier_timeout)
        if worker.is_alive():
            return None  # too slow: the rules decide
        return parse_classifier_answer(result.get("answer", ""))

    # ── installed models ────────────────────────────────────────────────

    def _with_fallback(self, decision: RouteDecision, *, auto: bool) -> RouteDecision:
        """Swap a model that is not installed for an installed one.

        Explicit choices only use the profile's own ``fallback`` list; "auto"
        also tries the default profile and any other chat profile.
        """
        profile = decision.profile
        if not auto and not profile.fallback:
            return decision
        if self._available(profile) is not False:
            return decision
        candidates = list(profile.fallback)
        if auto:
            candidates.append(self.config.runtime.default_model)
            candidates.extend(
                key for key, p in self.config.models.items() if p.role not in UTILITY_ROLES
            )
        tried = {profile.name}
        for candidate in candidates:
            alt = self.for_task(candidate)
            if alt.name in tried or alt.role in UTILITY_ROLES:
                continue
            if self.config.provider_for(alt).kind == "llama_activations":
                continue
            tried.add(alt.name)
            if self._available(alt) is not False:
                note = f"{profile.name} is not installed → {alt.name}"
                reason = f"{decision.reason}; {note}" if decision.reason else note
                return RouteDecision(
                    profile=alt,
                    requested=decision.requested,
                    route=decision.route,
                    reason=reason,
                    auto=decision.auto,
                    fallback_from=profile.name,
                )
        return decision

    def _available(self, profile: ModelProfile) -> bool | None:
        """Is the model installed on its provider? None = can't tell (cloud
        providers, unreachable runtime)."""
        runtime = self.runtime
        if runtime is None:
            return None
        try:
            provider_config = self.config.provider_for(profile)
        except ValueError:
            return None
        if provider_config.locality == "cloud":
            return None
        source = runtime
        provider_for = getattr(runtime, "provider_for", None)
        if callable(provider_for):
            try:
                source = provider_for(profile)
            except Exception:
                return None
        names = self._installed_names(provider_config.id, source)
        if names is None:
            return None
        return model_installed(profile.name, names)

    def _installed_names(self, cache_key: str, source: Any) -> set[str] | None:
        now = time.monotonic()
        with self._installed_lock:
            hit = self._installed.get(cache_key)
            if hit is not None and hit[0] > now:
                return hit[1]
        try:
            names: set[str] | None = {str(n) for n in source.list_models()}
            ttl = INSTALLED_TTL
        except Exception:
            names, ttl = None, INSTALLED_RETRY_TTL
        if names is not None and not names:
            names, ttl = None, INSTALLED_RETRY_TTL  # an empty listing tells nothing
        with self._installed_lock:
            self._installed[cache_key] = (now + ttl, names)
        return names


def model_installed(name: str, installed: set[str]) -> bool:
    """``name`` is in an Ollama listing (``foo`` matches ``foo:latest``)."""
    if name in installed:
        return True
    if ":" not in name and f"{name}:latest" in installed:
        return True
    return name.endswith(":latest") and name.removesuffix(":latest") in installed


__all__ = [
    "AUTO",
    "AUTO_ALIASES",
    "ModelRouter",
    "RouteDecision",
    "UTILITY_ROLES",
    "model_installed",
]
