from __future__ import annotations

from codeagents.core.config import AppConfig, ModelProfile, split_provider_prefix


class ModelRouter:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def for_task(self, task: str | None) -> ModelProfile:
        if task in {None, "", "chat", "general"}:
            return self.config.model("general")
        if task in {"code", "coding", "edit"}:
            return self.config.model("code")
        if task in {"fast", "autocomplete", "small"}:
            return self.config.model("code_fast")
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
