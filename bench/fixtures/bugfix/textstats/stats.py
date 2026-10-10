"""Statistics over numbers and words."""

from __future__ import annotations

import re
from collections import Counter

WORD_RE = re.compile(r"[a-zа-яё0-9']+")


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean() of empty data")
    return sum(values) / len(values)


def median(values: list[float]) -> float:
    if not values:
        raise ValueError("median() of empty data")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid] + ordered[mid + 1]) / 2


def word_frequencies(text: str) -> dict[str, int]:
    """Count words, ignoring case and punctuation."""
    words = text.lower().split()
    return dict(Counter(words))


def top_words(text: str, n: int = 3) -> list[tuple[str, int]]:
    """The ``n`` most frequent words; ties are broken alphabetically."""
    counts = word_frequencies(text)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]
