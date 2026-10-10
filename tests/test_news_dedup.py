from __future__ import annotations

from codeagents.news.dedup import (
    NearDuplicateIndex,
    canonical_url,
    display_url,
    minhash,
    minhash_from_bytes,
    minhash_to_bytes,
    url_domain,
)

from news_fakes import LONG_STORY


def test_canonical_url_drops_tracking_and_cosmetics() -> None:
    a = "http://www.Example.com/news/story/?utm_source=rss&utm_medium=x&id=7&fbclid=abc#top"
    b = "https://example.com/news/story?id=7"
    assert canonical_url(a) == canonical_url(b) == "https://example.com/news/story?id=7"


def test_canonical_url_amp_mobile_and_query_order() -> None:
    assert canonical_url("https://m.site.org/amp/a/b/") == "https://site.org/a/b"
    assert canonical_url("https://site.org/a/b/amp") == "https://site.org/a/b"
    assert canonical_url("https://site.org/p?b=2&a=1") == canonical_url("https://site.org/p?a=1&b=2")
    # Google News adds ?oc=5 to its redirect links.
    assert canonical_url("https://news.google.com/rss/articles/XYZ?oc=5") == (
        "https://news.google.com/rss/articles/XYZ"
    )
    # Non-web links pass through untouched.
    assert canonical_url("mailto:x@y.z") == "mailto:x@y.z"
    assert canonical_url("") == ""


def test_display_url_keeps_host_and_path() -> None:
    assert display_url("https://www.bbc.co.uk/news/x?at_medium=RSS&at_campaign=rss&id=2#c") == (
        "https://www.bbc.co.uk/news/x?id=2"
    )
    assert display_url("https://meduza.io/amp/news/1") == "https://meduza.io/amp/news/1"


def test_url_domain() -> None:
    assert url_domain("https://www.bbc.co.uk/news/1") == "bbc.co.uk"
    assert url_domain("https://news.ycombinator.com/item?id=1") == "news.ycombinator.com"


def test_minhash_finds_wire_copy_but_not_other_story() -> None:
    # A reprint with a dateline and different punctuation.
    copy = "LONDON, Oct 10 (Reuters) - " + LONG_STORY.replace("on Sunday", "on Sunday,")
    other = (
        "A football club announced the signing of a new striker on a four year contract after "
        "weeks of negotiations with the player's former team and his representatives, the club "
        "said in a statement on its website on Friday evening."
    )
    index = NearDuplicateIndex(threshold=0.8)
    index.add(1, minhash(LONG_STORY))
    assert index.match(minhash(copy)) == "1"
    assert index.match(minhash(other)) is None


def test_minhash_skips_short_texts_and_roundtrips() -> None:
    assert minhash("Too short to compare") is None
    mh = minhash(LONG_STORY)
    restored = minhash_from_bytes(minhash_to_bytes(mh))
    assert restored.jaccard(mh) == 1.0
    index = NearDuplicateIndex.from_rows([(5, minhash_to_bytes(mh)), (6, b"")])
    assert len(index) == 1
    assert index.match(mh) == "5"
