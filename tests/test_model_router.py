"""Model lineup config, the "Auto" router and thinking levels (add-router).

No model is called: the runtime is a fake that lists installed models and
answers the classifier.
"""

from __future__ import annotations

import textwrap
import threading
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.config import PROJECT_ROOT, AppConfig, ModelProfile, load_app_config
from codeagents.core.runtime.autoroute import classify_text, latest_turn, parse_classifier_answer
from codeagents.core.runtime.providers.base import map_think_level
from codeagents.core.runtime.reasoning import ReasoningOptions
from codeagents.core.runtime.providers.registry import RoutedRuntime
from codeagents.core.runtime.router import ModelRouter, model_installed
from codeagents.core.schemas import (
    AssistantMessage,
    AudioContent,
    Chat,
    ImageContent,
    TextContent,
    UserMessage,
)

LINEUP = """
[runtime]
base_url = "http://localhost:11434/v1"
default_model = "general"
embedding_model = "qwen3-embedding:0.6b"

[routing]
classifier = "fast"
classifier_timeout = 0.5

[models.general]
name = "gemma4:31b"
context_tokens = 32768

[models.code]
name = "qwen3.8:27b-mlx"
role = "coding"
reasoning_effort = "medium"
fallback = ["code_prev"]

[models.code_prev]
name = "qwen3.6:27b-coding-nvfp4"
role = "coding"

[models.reasoning]
name = "qwen3.8:27b-mlx"
role = "reasoning"
reasoning_effort = "high"
fallback = ["code_prev"]

[models.vision]
name = "qwen3.8:27b-mlx"
role = "vision"
reasoning_effort = "low"
fallback = ["general"]

[models.fast]
name = "qwen3.5:2b-q4_K_M"
role = "fast"
think = false
fallback = ["general"]

[models.titles]
name = "qwen3.5:2b-q4_K_M"
role = "titles"
reasoning_effort = "none"

[models.fim]
name = "qwen2.5-coder:1.5b-base"
role = "fim"
"""

INSTALLED = [
    "gemma4:31b",
    "qwen3.8:27b-mlx",
    "qwen3.6:27b-coding-nvfp4",
    "qwen3.5:2b-q4_K_M",
    "qwen2.5-coder:1.5b-base",
    "gemma4:e4b-mlx-bf16",
]


def _config(tmp_path: Path, body: str = LINEUP, extra: str = "") -> AppConfig:
    path = tmp_path / "models.toml"
    path.write_text(textwrap.dedent(body + extra), encoding="utf-8")
    return load_app_config(path)


class FakeRuntime:
    """Lists installed models and answers the classifier."""

    def __init__(self, installed: list[str] | None = None, answer: str = "general",
                 delay: float = 0.0, listens: tuple[str, ...] = ()) -> None:
        self.installed = list(INSTALLED if installed is None else installed)
        self.answer = answer
        self.delay = delay
        self.listens = listens
        self.list_calls = 0
        self.chats: list[tuple[str, str | None]] = []

    def list_models(self) -> list[str]:
        self.list_calls += 1
        return list(self.installed)

    def chat(self, *, model: ModelProfile, chat: Chat, reasoning_effort: str | None = None) -> str:
        self.chats.append((model.name, reasoning_effort))
        if self.delay:
            threading.Event().wait(self.delay)
        return self.answer

    def audio_caps(self, profile: ModelProfile):
        from codeagents.core.audio import AudioCaps

        return AudioCaps(profile.name in self.listens, source="runtime")


def _chat(*contents: Any, mode: str = "agent", history: list[Any] | None = None) -> Chat:
    messages = list(history or [])
    messages.append(UserMessage(index=len(messages), content=list(contents)))
    return Chat(id="c1", messages=messages, meta={"mode": mode})


def _text(value: str) -> TextContent:
    return TextContent(text=value)


# ── config ──────────────────────────────────────────────────────────────


def test_profile_keys_parse(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    assert cfg.models["code"].reasoning_effort == "medium"
    assert cfg.models["code"].fallback == ("code_prev",)
    assert cfg.models["fast"].reasoning_effort == "none"  # think = false
    assert cfg.models["general"].reasoning_effort is None
    assert cfg.routing.classifier == "fast" and cfg.routing.classifier_timeout == 0.5
    assert cfg.routing.plan_model == ""
    assert cfg.stt.engine == "auto"


def test_bad_effort_and_stt_engine_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reasoning_effort"):
        _config(tmp_path, LINEUP.replace('reasoning_effort = "medium"', 'reasoning_effort = "not-a-level"'))
    with pytest.raises(ValueError, match=r"\[stt\]\.engine"):
        _config(tmp_path, extra='\n[stt]\nengine = "whisper"\n')


def test_shipped_lineup() -> None:
    cfg = load_app_config(PROJECT_ROOT / "config" / "models.toml")
    assert cfg.models["code"].name == "qwen3.8:27b-mlx"
    assert cfg.models["code"].reasoning_effort in {"low", "medium"}
    assert "qwen3.6:27b-coding-nvfp4" in {
        cfg.models[k].name if k in cfg.models else k for k in cfg.models["code"].fallback
    }
    assert cfg.models["general"].name == "gemma4:31b"
    assert cfg.models["reasoning"].name == "qwen3.8:27b-mlx"
    assert cfg.models["reasoning"].reasoning_effort in {"high", "xhigh"}
    assert cfg.models["fast"].name == cfg.models["titles"].name == "qwen3.5:2b-q4_K_M"
    assert cfg.models["fast"].reasoning_effort == "low"
    assert cfg.models["fim"].name == "qwen2.5-coder:1.5b-base"
    assert cfg.models["vision"].name == "qwen3.8:27b-mlx"
    assert cfg.runtime.embedding_model == "qwen3-embedding:0.6b"
    assert not any(p.name == "gpt-oss:20b" for p in cfg.models.values())
    # Every shipped profile has a params file with Qwen's sampling.
    from codeagents.core.budget.params import params_path

    for profile in cfg.models.values():
        assert params_path(profile.name).exists(), profile.name


# ── for_task ────────────────────────────────────────────────────────────


def test_for_task_labels_and_names(tmp_path: Path) -> None:
    router = ModelRouter(_config(tmp_path))
    assert router.for_task("fast").key == "fast"
    assert router.for_task("code_fast").key == "fast"  # legacy label
    assert router.for_task("autocomplete").key == "fim"
    assert router.for_task("auto").key == "general"
    # A default-provider profile's runtime name brings its settings along;
    # the first profile in config order wins (code before reasoning).
    picked = router.for_task("qwen3.8:27b-mlx")
    assert picked.key == "code" and picked.reasoning_effort == "medium"
    assert router.for_task("qwen2.5:14b").notes.startswith("Direct Ollama model")


# ── route: explicit choices ─────────────────────────────────────────────


def test_explicit_choice_wins_and_skips_checks(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    router = ModelRouter(_config(tmp_path), runtime=runtime)
    chat = _chat(_text("what's the weather in Moscow?"))
    decision = router.route("qwen3.6:27b-coding-nvfp4", chat=chat)
    assert decision.profile.name == "qwen3.6:27b-coding-nvfp4"
    assert not decision.auto and decision.event_fields() == {}
    # A profile without fallbacks is used as is — no listing request.
    assert router.route("general", chat=chat).profile.key == "general"
    assert runtime.list_calls == 0 and runtime.chats == []


def test_explicit_profile_falls_back_when_not_installed(tmp_path: Path) -> None:
    runtime = FakeRuntime(installed=[m for m in INSTALLED if not m.startswith("qwen3.8")])
    router = ModelRouter(_config(tmp_path), runtime=runtime)
    decision = router.route("code", chat=_chat(_text("fix the bug")))
    assert decision.profile.name == "qwen3.6:27b-coding-nvfp4"
    assert decision.fallback_from == "qwen3.8:27b-mlx"
    fields = decision.event_fields()
    assert "not installed" in fields["reason"] and fields["profile"] == "code_prev"
    # The listing is cached.
    router.route("code", chat=_chat(_text("fix the bug")))
    assert runtime.list_calls == 1


def test_unreachable_runtime_keeps_the_choice(tmp_path: Path) -> None:
    class Down(FakeRuntime):
        def list_models(self) -> list[str]:
            raise OSError("connection refused")

    router = ModelRouter(_config(tmp_path), runtime=Down())
    assert router.route("code", chat=_chat(_text("x"))).profile.key == "code"


def test_model_installed_matches_latest_tag() -> None:
    assert model_installed("llama3", {"llama3:latest"})
    assert model_installed("llama3:latest", {"llama3"})
    assert not model_installed("qwen3.8:27b-mlx", {"qwen3.8:27b"})


# ── route: auto ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "mode", "profile"),
    [
        ("Алло, привет. Слушай, можешь мне найти погоду в Москве за сегодня?", "agent", "general"),
        ("Fix the failing test in src/app.py", "ask", "code"),
        ("Напиши игру тетрис на JavaScript", "agent", "code"),
        ("Traceback (most recent call last):\n  File \"x.py\"\nValueError: bad", "ask", "code"),
        ("who won the football game yesterday", "agent", "general"),
        ("Докажи, что корень из двух иррационален", "ask", "reasoning"),
        ("Привет!", "ask", "fast"),
        ("Расскажи про Вторую мировую войну, её историю", "agent", "general"),
    ],
)
def test_auto_rules(tmp_path: Path, text: str, mode: str, profile: str) -> None:
    runtime = FakeRuntime()
    router = ModelRouter(_config(tmp_path), runtime=runtime)
    decision = router.route("auto", chat=_chat(_text(text), mode=mode))
    assert decision.auto and decision.profile.key == profile, decision.reason
    fields = decision.event_fields()
    assert fields["auto"] is True and fields["reason"] and fields["route"]
    assert runtime.chats == []  # rules decided: no classifier call


def test_auto_image_goes_to_vision(tmp_path: Path) -> None:
    router = ModelRouter(_config(tmp_path), runtime=FakeRuntime())
    chat = _chat(_text("what is on this screenshot?"), ImageContent(image="data:image/png;base64,QUJD"))
    decision = router.route("auto", chat=chat)
    assert decision.profile.key == "vision" and decision.reason == "image attached"


def test_auto_voice_transcript_is_routed_as_text(tmp_path: Path) -> None:
    router = ModelRouter(_config(tmp_path), runtime=FakeRuntime())
    clip = AudioContent(path="a_1.wav", attachment_id="a_1", duration_s=5.7,
                        audio="Найди погоду в Москве за сегодня")
    decision = router.route("auto", chat=_chat(clip))
    assert decision.profile.key == "general"
    assert "voice transcript" in decision.reason


def test_auto_untranscribed_voice_goes_to_a_listener(tmp_path: Path) -> None:
    runtime = FakeRuntime(listens=("gemma4:e4b-mlx-bf16",))
    cfg = _config(tmp_path, extra='\n[models.voice]\nname = "gemma4:e4b-mlx-bf16"\n')
    router = ModelRouter(cfg, runtime=runtime)
    decision = router.route("auto", chat=_chat(AudioContent(path="a_1.wav", attachment_id="a_1")))
    assert decision.profile.name == "gemma4:e4b-mlx-bf16" and decision.route == "audio"


def test_auto_follow_up_stays_on_the_previous_model(tmp_path: Path) -> None:
    router = ModelRouter(_config(tmp_path), runtime=FakeRuntime())
    history = [
        UserMessage(index=0, content=[_text("напиши тетрис")]),
        AssistantMessage(index=1, content=[_text("Готово.")], model="qwen3.8:27b-mlx"),
    ]
    decision = router.route("auto", chat=_chat(_text("ок, давай"), history=history))
    assert decision.profile.key == "code" and decision.route == "follow-up"
    # A clear new topic still switches.
    decision = router.route("auto", chat=_chat(_text("а какая погода завтра?"), history=history))
    assert decision.profile.key == "general"
    # The small-talk model doesn't hold the conversation.
    chatty = [
        UserMessage(index=0, content=[_text("привет")]),
        AssistantMessage(index=1, content=[_text("Привет!")], model="qwen3.5:2b-q4_K_M"),
    ]
    decision = router.route("auto", chat=_chat(_text("расскажи подробнее"), history=chatty))
    assert decision.route != "follow-up"


def test_profiling_requires_an_explicit_choice(tmp_path: Path) -> None:
    cfg = _config(tmp_path, extra="""
[providers.probe]
kind = "llama_activations"
[models.profile]
name = "sampled-model"
provider = "probe"
context_tokens = 8192
""")
    # Even when this is the only installed model and it answered the last turn.
    router = ModelRouter(cfg, runtime=FakeRuntime(installed=["sampled-model"]))
    history = [AssistantMessage(index=0, content=[_text("Готово.")], model="sampled-model")]
    for text in ("ок, давай", "Fix the bug in main.py"):
        assert router.route("auto", chat=_chat(_text(text), history=history)).profile.key != "profile"
    assert router.route("profile").profile.provider == "probe"


def test_auto_unclear_text_asks_the_classifier(tmp_path: Path) -> None:
    runtime = FakeRuntime(answer="reasoning")
    router = ModelRouter(_config(tmp_path), runtime=runtime)
    decision = router.route("auto", chat=_chat(_text("помоги разобраться с этим")))
    assert decision.profile.key == "reasoning"
    assert runtime.chats == [("qwen3.5:2b-q4_K_M", "none")]
    assert "classified by qwen3.5:2b-q4_K_M" in decision.reason


def test_auto_classifier_timeout_falls_back_to_mode_default(tmp_path: Path) -> None:
    runtime = FakeRuntime(answer="general", delay=2.0)
    router = ModelRouter(_config(tmp_path), runtime=runtime)
    agent = router.route("auto", chat=_chat(_text("помоги разобраться с этим"), mode="agent"))
    assert agent.profile.key == "code" and "agent mode default" in agent.reason
    ask = router.route("auto", chat=_chat(_text("помоги разобраться с этим"), mode="ask"))
    assert ask.profile.key == "general"


def test_auto_without_classifier_uses_rules_only(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    router = ModelRouter(_config(tmp_path, LINEUP.replace('classifier = "fast"', 'classifier = ""')),
                         runtime=runtime)
    decision = router.route("auto", chat=_chat(_text("помоги разобраться с этим"), mode="ask"))
    assert decision.profile.key == "general" and runtime.chats == []


def test_auto_research_mode_matches_ask(tmp_path: Path) -> None:
    router = ModelRouter(_config(tmp_path), runtime=FakeRuntime())
    decision = router.route("auto", chat=_chat(_text("refactor the parser"), mode="research"))
    assert decision == router.route("auto", chat=_chat(_text("refactor the parser"), mode="ask"))


def test_auto_falls_back_to_an_installed_model(tmp_path: Path) -> None:
    runtime = FakeRuntime(installed=["gemma4:31b"])
    router = ModelRouter(_config(tmp_path), runtime=runtime)
    decision = router.route("auto", chat=_chat(_text("Fix the bug in main.py")))
    assert decision.profile.name == "gemma4:31b"
    assert "qwen3.8:27b-mlx is not installed" in decision.reason


# ── imp-architect ───────────────────────────────────────────────────────


def test_plan_model_for_auto_and_unnamed_plan_turns(tmp_path: Path) -> None:
    cfg = _config(tmp_path, LINEUP.replace('classifier_timeout = 0.5',
                                           'classifier_timeout = 0.5\nplan_model = "architect"'),
                  extra='\n[providers.deepseek]\nbase_url = "https://api.deepseek.com"\n'
                  '\n[models.architect]\nname = "deepseek-flash"\nprovider = "deepseek"\n')
    router = ModelRouter(cfg, runtime=FakeRuntime())
    plan = _chat(_text("Plan a refactor of the storage layer"), mode="plan")
    assert router.route("auto", chat=plan).profile.key == "architect"
    assert router.route("", chat=plan).profile.key == "architect"
    # Build (agent mode) stays on the local code model.
    build = _chat(_text("Build the plan: refactor the storage layer"), mode="agent")
    assert router.route("auto", chat=build).profile.key == "code"
    # An explicit model choice wins in plan mode too.
    assert router.route("gemma4:31b", chat=plan).profile.key == "general"
    # A follow-up after the plan, now in agent mode, leaves the planner.
    history = [
        UserMessage(index=0, content=[_text("Plan a refactor of the storage layer")]),
        AssistantMessage(index=1, content=[_text("1. ... 2. ...")], model="deepseek-flash"),
    ]
    go = _chat(_text("давай"), mode="agent", history=history)
    decision = router.route("auto", chat=go)
    assert decision.profile.provider is None and decision.route != "follow-up"


def test_architect_preset_plans_in_the_cloud() -> None:
    cfg = load_app_config(PROJECT_ROOT / "config" / "providers.example.toml")
    assert cfg.routing.plan_model == "architect"
    router = ModelRouter(cfg, runtime=FakeRuntime())
    plan = _chat(_text("Plan a refactor of the storage layer"), mode="plan")
    decision = router.route("auto", chat=plan)
    assert decision.profile.provider == "deepseek" and decision.route == "plan"
    # Shipped config: opt-in, nothing is planned in the cloud by default.
    assert load_app_config(PROJECT_ROOT / "config" / "models.toml").routing.plan_model == ""


def test_plan_without_plan_model_stays_local(tmp_path: Path) -> None:
    router = ModelRouter(_config(tmp_path), runtime=FakeRuntime())
    plan = _chat(_text("Plan the new feature for main.py"), mode="plan")
    assert router.route("auto", chat=plan).profile.key == "code"


# ── autoroute helpers ───────────────────────────────────────────────────


def test_latest_turn_signals() -> None:
    chat = _chat(_text("look"), ImageContent(image="x"), AudioContent(path="a.wav"),
                 AudioContent(path="b.wav", audio="hello there"))
    turn = latest_turn(chat)
    assert turn.images == 1 and turn.recordings == 2 and turn.untranscribed == 1
    assert turn.text == "look\nhello there"


def test_small_talk_only_on_the_first_turn() -> None:
    assert classify_text("спасибо!").label == "fast"
    assert classify_text("спасибо!", first_turn=False).label is None


def test_parse_classifier_answer() -> None:
    assert parse_classifier_answer("<think>hm</think> Code.") == "code"
    assert parse_classifier_answer("chat") == "fast"
    assert parse_classifier_answer("I don't know") is None


# ── thinking levels ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("effort", "values", "expected"),
    [
        ("none", [False, True], False),
        ("medium", [False, True], True),
        ("medium", ["low", "medium", "high"], "medium"),
        ("high", ["low", "medium", "xhigh"], "xhigh"),
        ("xhigh", ["low", "medium", "high"], "high"),
        ("minimal", ["low", "medium", "high"], "low"),
        ("medium", ["low", "xhigh"], "low"),
        ("medium", None, None),
    ],
)
def test_map_think_level(effort: str, values: Any, expected: Any) -> None:
    assert map_think_level(effort, values) == expected


def test_routed_runtime_applies_the_profile_effort(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    runtime = RoutedRuntime(cfg)
    seen: list[Any] = []

    class Provider:
        def chat_stream(self, **kwargs: Any):
            seen.append(kwargs.get("reasoning_effort"))
            yield {"type": "done"}

        def chat(self, **kwargs: Any) -> str:
            seen.append(kwargs.get("reasoning_effort"))
            return ""

    runtime.provider_for = lambda _model: Provider()  # type: ignore[method-assign]
    list(runtime.chat_stream(model=cfg.models["code"], messages=[]))
    list(runtime.chat_stream(model=cfg.models["code"], messages=[], reasoning_effort="none"))
    list(runtime.chat_stream(model=cfg.models["general"], messages=[]))
    runtime.chat(model=cfg.models["reasoning"], chat=Chat(messages=[]))
    assert seen == ["medium", "none", None, "high"]


def test_shipped_lineup_think_levels_and_windows_on_native_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The profile's reasoning_effort reaches Ollama's native ``think`` field
    (the default runtime), and each local window is the params file's num_ctx."""
    from codeagents.core.runtime.providers.ollama import OllamaNativeProvider

    cfg = load_app_config(PROJECT_ROOT / "config" / "models.toml")
    assert cfg.runtime.kind == "ollama"
    # One window per model, from registry/model_params (no context_tokens).
    windows = {key: cfg.models[key].context_tokens for key in cfg.models}
    assert windows["general"] == 65536
    for key in ("code", "code_prev", "reasoning", "vision", "fast", "titles"):
        assert windows[key] == 32768, key
    assert windows["fim"] == 8192

    levels = {"qwen3.8:27b-mlx": ("low", "medium", "xhigh"), "qwen3.5:2b-q4_K_M": (False, True)}
    monkeypatch.setattr(
        OllamaNativeProvider, "_ollama_reasoning_options", lambda self, root, name: ReasoningOptions(levels.get(name, ()))
    )
    sent: list[dict[str, Any]] = []

    def capture(self, url, payload=None, *, method=None):  # noqa: ANN001
        sent.append(payload)
        raise RuntimeError("captured")

    monkeypatch.setattr(OllamaNativeProvider, "_request", capture)
    runtime = RoutedRuntime(cfg)
    think = {}
    for key in ("code", "reasoning", "vision", "fast", "titles"):
        assert isinstance(runtime.provider_for(cfg.models[key]), OllamaNativeProvider)
        with pytest.raises(RuntimeError, match="captured"):
            list(runtime.chat_stream(model=cfg.models[key], messages=[{"role": "user", "content": "hi"}]))
        think[key] = sent[-1].get("think")
        assert sent[-1]["options"]["num_ctx"] == windows[key]
    # Qwen3.8 has low/medium/xhigh: "high" is sent as "xhigh".
    assert think == {
        "code": "low", "reasoning": "xhigh", "vision": "low", "fast": True, "titles": False,
    }


def test_maintenance_selects_local_coder_and_falls_back_without_classifying(tmp_path):
    cfg = _config(tmp_path, extra='''
[models.maintenance]
name = "qwen3.5:9b-q4_K_M"
reasoning_effort = "low"
fallback = ["code"]
''')
    chat = _chat(_text("Inspect this repository"), mode="agent")
    for installed, expected in [
        (["qwen3.5:9b-q4_K_M", *INSTALLED], "maintenance"), (INSTALLED, "code"),
    ]:
        runtime = FakeRuntime(installed)
        selected = ModelRouter(cfg, runtime=runtime).route("maintenance", chat=chat)
        assert selected.profile.key == expected
        assert not runtime.chats
