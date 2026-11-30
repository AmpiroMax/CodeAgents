"""Shared text normalization and extraction."""

import unicodedata

_CYRILLIC = dict(
    zip(
        "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
        "a b v g d e e zh z i y k l m n o p r s t u f kh ts ch sh shch  y  e yu ya".split(" "),
    )
)


def transliterate(text: str) -> str:
    return "".join(_CYRILLIC.get(ch, ch) for ch in text.lower())


def fold(text: str) -> str:
    """Lower-case approximation used for matching citation metadata."""
    text = unicodedata.normalize("NFKD", text or "")
    return transliterate("".join(ch for ch in text if not unicodedata.combining(ch)))


def message_content_text(content: object) -> str:
    """Extract text from a plain or multipart model message."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "\n".join(parts)
