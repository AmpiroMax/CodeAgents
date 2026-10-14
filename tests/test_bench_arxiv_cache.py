"""arXiv lookups for the citation grader: throttle, Retry-After, cache.

On 2026-10-11 and -12 one HTTP 429 voided the qwen3.8 dexterous grade
("arXiv unavailable", two retries 3 s apart).
"""

from __future__ import annotations

import io
import urllib.error
from datetime import datetime, timezone
from email.message import Message
from pathlib import Path

import pytest

from codeagents.bench import citations

FIXTURES = Path(__file__).parent / "fixtures" / "bench" / "dexterous"
BODY = (FIXTURES / "arxiv.xml").read_bytes()


def _http_429(retry_after: str | None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(citations.ARXIV_API, 429, "Too Many Requests", headers, io.BytesIO(b""))


@pytest.fixture(autouse=True)
def _api_up(monkeypatch) -> None:
    monkeypatch.setattr(citations, "_api_down_until", 0.0)


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    waits: list[float] = []
    monkeypatch.setattr(citations.time, "sleep", waits.append)
    return waits


def test_a_429_waits_for_retry_after_then_succeeds(monkeypatch, sleeps, tmp_path: Path) -> None:
    answers = [_http_429("7"), _http_429(None), None]

    def fake_urlopen(request, timeout):
        answer = answers.pop(0)
        if answer is not None:
            raise answer
        return io.BytesIO(BODY)

    monkeypatch.setattr(citations.urllib.request, "urlopen", fake_urlopen)
    records = citations.lookup_arxiv(["2610.10283"], cache=None)
    assert "2610.10283" in records
    # Retry-After 7 s, then the 2nd backoff step (3 s x 2); throttle waits
    # (< 3 s, between requests) come in between.
    assert 7.0 in sleeps and 6.0 in sleeps


def test_backoff_doubles_and_gives_up(monkeypatch, sleeps) -> None:
    def down(request, timeout):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(citations.urllib.request, "urlopen", down)
    with pytest.raises(citations.ArxivUnavailable):
        citations.lookup_arxiv(["2610.10283"], cache=None, retries=4)
    assert [s for s in sleeps if s >= 3.0 and s in (3.0, 6.0, 12.0, 24.0)] == [3.0, 6.0, 12.0, 24.0]


def test_requests_are_spaced_by_three_seconds(monkeypatch, sleeps) -> None:
    clock = [100.0]
    monkeypatch.setattr(citations.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(citations, "_last_request", 99.0)
    citations._throttle()
    assert sleeps == [2.0]


def test_retry_after_parses_seconds_and_dates() -> None:
    now = datetime(2026, 10, 14, 12, 0, 0, tzinfo=timezone.utc)
    assert citations.retry_after_seconds("12") == 12.0
    assert citations.retry_after_seconds("Wed, 14 Oct 2026 12:00:30 GMT", now=now) == 30.0
    assert citations.retry_after_seconds("soon") is None
    assert citations.retry_after_seconds(None) is None


def test_cache_answers_without_the_network(monkeypatch, sleeps, tmp_path: Path) -> None:
    cache = citations.ArxivCache(tmp_path / "arxiv.sqlite3")
    calls: list[str] = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(BODY)

    monkeypatch.setattr(citations.urllib.request, "urlopen", fake_urlopen)
    first = citations.lookup_arxiv(["2610.10283", "2610.99999"], cache=cache)
    assert "2610.10283" in first and "2610.99999" not in first and len(calls) == 1
    # Next night: both answers (found and "no such ID") come from the cache.
    def down(request, timeout):
        raise AssertionError("no request expected")

    monkeypatch.setattr(citations.urllib.request, "urlopen", down)
    again = citations.lookup_arxiv(["2610.10283", "2610.99999"], cache=cache)
    assert again == first
    # Only the missing IDs are fetched.
    monkeypatch.setattr(citations.urllib.request, "urlopen", fake_urlopen)
    citations.lookup_arxiv(["2610.10283", "2403.12421"], cache=cache)
    assert len(calls) == 2 and "id_list=2403.12421&" in calls[1]


def test_cache_entries_expire(tmp_path: Path) -> None:
    cache = citations.ArxivCache(tmp_path / "arxiv.sqlite3")
    record = citations.ArxivRecord("2610.10283", "Title", ("A. Author",))
    cache.put(["2610.10283", "2610.99999"], {"2610.10283": record}, now=0.0)
    assert cache.get(["2610.10283", "2610.99999"], now=3600.0) == {"2610.10283": record, "2610.99999": None}
    # "No such ID" is re-checked after a day, a found paper after a month.
    assert cache.get(["2610.10283", "2610.99999"], now=2 * 86400.0) == {"2610.10283": record}
    assert cache.get(["2610.10283"], now=31 * 86400.0) == {}


def test_default_cache_follows_the_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(citations.ARXIV_CACHE_ENV, str(tmp_path / "c.sqlite3"))
    assert citations.ArxivCache.default().path == tmp_path / "c.sqlite3"
    monkeypatch.setenv(citations.ARXIV_CACHE_ENV, "0")
    assert citations.ArxivCache.default() is None


ABS_PAGE = """<html><head>
<meta name="citation_title" content="Temporal Visuo-Tactile Learning for Dexterous Grasp Stability" />
<meta name="citation_author" content="Nakahara, Ken" />
<meta name="citation_author" content="Calandra, Roberto" />
</head></html>"""


def test_abs_page_parsing() -> None:
    record = citations.parse_abs_page("2610.10283", ABS_PAGE)
    assert record == citations.ArxivRecord(
        "2610.10283", "Temporal Visuo-Tactile Learning for Dexterous Grasp Stability", ("Ken Nakahara", "Roberto Calandra")
    )
    assert citations.parse_abs_page("x", "<html></html>") is None


def test_a_rate_limited_api_falls_back_to_the_abstract_pages(monkeypatch, sleeps) -> None:
    """2026-10-14: export.arxiv.org answered 429/503 (no Retry-After) for
    minutes while arxiv.org/abs pages loaded in 0.3 s."""
    seen: list[str] = []

    def fake_urlopen(request, timeout):
        seen.append(request.full_url)
        if "export.arxiv.org" in request.full_url:
            raise _http_429(None)
        if request.full_url.endswith("2610.99999"):
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", Message(), io.BytesIO(b""))
        return io.BytesIO(ABS_PAGE.encode())

    monkeypatch.setattr(citations.urllib.request, "urlopen", fake_urlopen)
    records = citations.lookup_arxiv(["2610.10283", "2610.99999"], cache=None, retries=1)
    assert list(records) == ["2610.10283"] and records["2610.10283"].authors[0] == "Ken Nakahara"
    assert sum("export.arxiv.org" in url for url in seen) == 2
    assert seen[-2:] == [citations.ARXIV_ABS + "2610.10283", citations.ARXIV_ABS + "2610.99999"]
    # The next lookup of this process skips the API that just gave up.
    seen.clear()
    citations.lookup_arxiv(["2610.10283"], cache=None, retries=1)
    assert seen == [citations.ARXIV_ABS + "2610.10283"]
