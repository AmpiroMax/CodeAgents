import pytest

from textstats import mean, median, top_words, word_frequencies


def test_mean():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_empty():
    with pytest.raises(ValueError):
        mean([])


def test_median_odd():
    assert median([3, 1, 2]) == 2


def test_median_even():
    assert median([4, 1, 3, 2]) == 2.5
    assert median([10, 20]) == 15


def test_word_frequencies_ignores_case_and_punctuation():
    text = "Hello, world! Hello again."
    assert word_frequencies(text) == {"hello": 2, "world": 1, "again": 1}


def test_top_words():
    text = "b a c a b a"
    assert top_words(text, 2) == [("a", 3), ("b", 2)]
