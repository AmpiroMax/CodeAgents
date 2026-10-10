"""Rules behind the "Auto" model choice (``ModelRouter.route``).

Pure functions over a chat: what the latest user turn carries (text,
transcripts, images, recordings) and which kind of model its text asks for.
The router turns the verdict into a profile; the tiny-model classifier is
consulted only when :func:`classify_text` has no verdict.

Labels: ``code`` (programming, files, apps, games), ``general`` (questions
about the world, writing, translation), ``reasoning`` (math, proofs),
``fast`` (greetings and thanks).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

LABELS = ("code", "general", "reasoning", "fast")


@dataclass(frozen=True)
class TurnSignals:
    """The latest user turn: typed text plus recording transcripts."""

    text: str = ""
    images: int = 0
    recordings: int = 0
    # Recordings without a transcript (speech-to-text failed or is off).
    untranscribed: int = 0
    # Runtime name of the model that answered the previous turn, if any.
    previous_model: str = ""


@dataclass(frozen=True)
class TextVerdict:
    label: str | None  # one of LABELS; None = no clear signal
    reason: str = ""


def latest_turn(chat: Any) -> TurnSignals:
    """Signals of the last user message of ``chat`` (a :class:`Chat`)."""
    from codeagents.core.schemas import (
        AssistantMessage,
        AudioContent,
        FileContent,
        ImageContent,
        TextContent,
        UserMessage,
    )

    messages = list(getattr(chat, "messages", None) or [])
    last_user = next(
        (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], UserMessage)),
        None,
    )
    if last_user is None:
        return TurnSignals()
    previous = next(
        (
            str(m.model)
            for m in reversed(messages[:last_user])
            if isinstance(m, AssistantMessage) and getattr(m, "model", None)
        ),
        "",
    )
    texts: list[str] = []
    images = recordings = untranscribed = 0
    for item in messages[last_user].content:
        if isinstance(item, TextContent):
            if not (item.meta or {}).get("inbox"):
                texts.append(item.text)
        elif isinstance(item, ImageContent):
            images += 1
        elif isinstance(item, FileContent):
            if str(item.file.media_type or "").startswith("image/"):
                images += 1
        elif isinstance(item, AudioContent):
            if item.path:
                recordings += 1
                if item.audio.strip():
                    texts.append(item.audio)
                else:
                    untranscribed += 1
            elif item.audio.strip():
                texts.append(item.audio)
    return TurnSignals(
        text="\n".join(t for t in texts if t.strip()).strip(),
        images=images,
        recordings=recordings,
        untranscribed=untranscribed,
        previous_model=previous,
    )


# ── text rules ──────────────────────────────────────────────────────────

_CODE_EXTENSIONS = (
    "py|pyi|ipynb|ts|tsx|js|jsx|mjs|cjs|rs|go|java|kt|swift|c|cc|cpp|h|hpp|cs|rb|php|"
    "sh|zsh|bash|toml|ya?ml|json|sql|html?|css|scss|vue|svelte|lua|dart|scala|gradle|lock"
)

# (pattern, short description); each matching pattern counts once.
_CODE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.IGNORECASE), d)
    for p, d in (
        (r"```", "code block"),
        (rf"\b[\w./-]+\.(?:{_CODE_EXTENSIONS})\b", "file name"),
        (r"traceback \(most recent call last\)|\bstack ?trace\b|\bpanicked at\b|\bsegfault|"
         r"\b\w+(?:error|exception)\b:", "error output"),
        (r"\b[a-z_][a-z0-9_]*\([^()\n]{0,40}\)", "call syntax"),
        (r"\b(?:code|coding|function|method|class|bug|refactor\w*|unit tests?|pytest|vitest|"
         r"compile\w*|commit|git|repo(?:sitory)?|script|implement\w*|debug\w*|endpoint|api|"
         r"deploy\w*|lint\w*|typescript|javascript|python|rust|golang|kotlin|regex|sql|docker|"
         r"kubernetes|frontend|backend|react|website|web ?app|game|cli|library|package|"
         r"dependenc(?:y|ies)|npm|pip|cargo|pull request|diff|variable|array|database|"
         r"algorithm|compiler|module|import|build|test suite|codebase)\b", "programming terms"),
        (r"(?:\bкод\w*|функци\w*|\bкласс\w*|\bбаг\w*|рефактор\w*|\bтест\w*|компил\w*|"
         r"\bсборк\w*|\bсобер\w*|коммит\w*|репозитор\w*|скрипт\w*|реализ\w*|исправ\w*|"
         r"почин\w*|отлад\w*|эндпоинт\w*|деплой\w*|программ\w*|\bсайт\w*|\bигр[уаыеой]\w*|"
         r"приложени\w*|библиотек\w*|зависимост\w*|переменн\w*|массив\w*|алгоритм\w*|"
         r"фронтенд\w*|бэкенд\w*|вёрстк\w*|верстк\w*|\bфайл\w*|\bпапк\w*|директори\w*|"
         r"терминал\w*|\bмодул\w*|импорт\w*|база данных|базу данных|\bбд\b)",
         "programming terms (ru)"),
    )
)

_WORLD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.IGNORECASE), d)
    for p, d in (
        (r"\b(?:weather|forecast|temperature outside|news|headlines?|exchange rate|stock price|"
         r"bitcoin|price of|how much does|who is|who was|when did|when was|where is|capital of|"
         r"population|recipe|translate|translation|history of|movie|film|novel|song|lyrics|"
         r"football|election|president|restaurant|flight|travel|holiday|vacation|symptoms?|"
         r"doctor|today'?s|tomorrow|yesterday)\b", "world/general question"),
        (r"(?:погод\w*|прогноз\w*|новост\w*|курс\w* (?:валют|доллар|евро|рубл)\w*|"
         r"сколько стоит|\bцен[аыуе]\b|стоимост\w*|кто так\w*|кто был\w*|когда был\w*|"
         r"где наход\w*|столиц\w*|населени\w*|рецепт\w*|переведи|перевод\w*|истори[яию]\b|"
         r"фильм\w*|\bкниг\w*|\bпесн\w*|\bматч\w*|выбор\w*|президент\w*|ресторан\w*|"
         r"\bрейс\w*|\bбилет\w*|путешеств\w*|отпуск\w*|здоровь\w*|симптом\w*|\bврач\w*|"
         r"сегодня|завтра|вчера)", "world/general question (ru)"),
    )
)

_REASONING_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.IGNORECASE), d)
    for p, d in (
        (r"\b(?:prove|proof|theorem|lemma|derive the|integral|differential equation|olympiad|"
         r"probability that|combinatorics|logic puzzle)\b", "math/proof"),
        (r"(?:докажи\w*|доказательств\w*|теорем\w*|выведи формул\w*|интеграл\w*|"
         r"уравнени\w*|олимпиад\w*|вероятност\w*|комбинатор\w*|головоломк\w*)", "math/proof (ru)"),
    )
)

_SMALL_TALK = re.compile(
    r"^\W*(?:hi|hello|hey|yo|thanks|thank you|thx|good (?:morning|evening|night)|bye|"
    r"how are you|привет\w*|здравствуй\w*|здорово|спасибо|благодарю|пока|доброе утро|"
    r"добрый (?:день|вечер)|спокойной ночи|как дела|как ты)\b",
    re.IGNORECASE,
)


def _hits(patterns: tuple[tuple[re.Pattern[str], str], ...], text: str) -> list[str]:
    """Distinct matched words, in order (also shown to the user as the reason)."""
    found: list[str] = []
    for pattern, _ in patterns:
        for match in pattern.finditer(text):
            word = match.group(0).strip()[:30]
            if word.lower() not in (f.lower() for f in found):
                found.append(word)
    return found


def _quote(words: list[str]) -> str:
    return ", ".join(f"«{w}»" for w in words[:3])


def classify_text(text: str, *, first_turn: bool = True) -> TextVerdict:
    """Rule verdict for a message; ``label=None`` when nothing is clear.

    Small talk is only a verdict on the first turn: a short "thanks" or
    "ok" later in a conversation is a follow-up, not a new topic.
    """
    text = (text or "").strip()
    if not text:
        return TextVerdict(None, "empty message")
    code = _hits(_CODE_PATTERNS, text)
    world = _hits(_WORLD_PATTERNS, text)
    reasoning = _hits(_REASONING_PATTERNS, text)
    if code and len(code) >= len(world):
        return TextVerdict("code", f"code request: {_quote(code)}")
    if world and len(world) > len(code):
        return TextVerdict("general", f"general question: {_quote(world)}")
    if reasoning:
        return TextVerdict("reasoning", f"math/proof: {_quote(reasoning)}")
    words = len(text.split())
    if first_turn and words <= 6 and _SMALL_TALK.search(text):
        return TextVerdict("fast", "small talk")
    return TextVerdict(None, "no clear signal")


# ── tiny-model classification ───────────────────────────────────────────

CLASSIFIER_PROMPT = (
    "You route a user's message to a model. Labels:\n"
    "code - programming, files, repositories, debugging, building apps, sites or games;\n"
    "general - questions about the world, facts, news, weather, advice, writing, translation;\n"
    "reasoning - math, proofs, hard logic puzzles;\n"
    "chat - greetings, thanks, small talk.\n"
    "Reply with exactly one label."
)

_CLASSIFIER_LABELS = {"code": "code", "general": "general", "reasoning": "reasoning", "chat": "fast"}


def parse_classifier_answer(answer: str) -> str | None:
    """First known label in a classifier reply (``chat`` → ``fast``)."""
    cleaned = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S).lower()
    for word in re.findall(r"[a-z]+", cleaned):
        if word in _CLASSIFIER_LABELS:
            return _CLASSIFIER_LABELS[word]
    return None


__all__ = [
    "CLASSIFIER_PROMPT",
    "LABELS",
    "TextVerdict",
    "TurnSignals",
    "classify_text",
    "latest_turn",
    "parse_classifier_answer",
]
