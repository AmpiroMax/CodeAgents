"""News configuration: sources, pipeline settings and watchlists.

* ``registry/news/sources.toml`` — ``[settings]``, ``[notify]`` and one
  ``[[source]]`` table per feed / query (kinds: ``rss``, ``google_news``,
  ``hn``, ``gdelt``, ``rsshub``).
* ``registry/news/watchlists.toml`` — the shipped default watchlist
  (``[[topic]]`` tables: name, keywords, embedding threshold, notify). It is
  tracked by git and never rewritten: on first use it is copied to the
  user's own ``.codeagents/news/watchlists.toml``, which the agent tool
  ``news_watch``, the CLI and the GUI edit (kept to plain values).

Runtime data lives under ``<repo>/.codeagents/``: the SQLite store
``news.sqlite3``, the user's ``news/watchlists.toml`` and rendered digests in
``news/digests/``. Environment overrides (``CODEAGENTS_NEWS_SOURCES``,
``CODEAGENTS_NEWS_WATCHLISTS``, ``CODEAGENTS_NEWS_WATCHLISTS_SEED``,
``CODEAGENTS_NEWS_DB``, ``CODEAGENTS_NEWS_DIR``) point everything elsewhere,
which the tests use.
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from codeagents.core.config import PROJECT_ROOT

SOURCE_KINDS = ("rss", "google_news", "hn", "gdelt", "rsshub")


@dataclass(frozen=True)
class NewsPaths:
    sources: Path
    watchlists: Path  # the user's watchlist, edited by news_watch / CLI / GUI
    db: Path
    data_dir: Path
    # Shipped default copied to ``watchlists`` the first time it is needed.
    watchlists_seed: Path | None = None

    @property
    def digests_dir(self) -> Path:
        return self.data_dir / "digests"

    @property
    def fetch_lock(self) -> Path:
        return self.data_dir / "fetch.lock"


def default_paths() -> NewsPaths:
    registry = PROJECT_ROOT / "registry" / "news"
    data = Path(os.environ.get("CODEAGENTS_NEWS_DIR") or PROJECT_ROOT / ".codeagents" / "news")
    return NewsPaths(
        sources=Path(os.environ.get("CODEAGENTS_NEWS_SOURCES") or registry / "sources.toml"),
        watchlists=Path(os.environ.get("CODEAGENTS_NEWS_WATCHLISTS") or data / "watchlists.toml"),
        db=Path(os.environ.get("CODEAGENTS_NEWS_DB") or data.parent / "news.sqlite3"),
        data_dir=data,
        watchlists_seed=Path(
            os.environ.get("CODEAGENTS_NEWS_WATCHLISTS_SEED") or registry / "watchlists.toml"
        ),
    )


@dataclass(frozen=True)
class SourceSpec:
    name: str
    kind: str
    url: str = ""
    query: str = ""
    route: str = ""  # RSSHub route, e.g. /telegram/channel/durov
    lang: str = ""
    region: str = ""  # Google News country, e.g. RU / US
    when: str = "1d"  # Google News freshness window
    timespan: str = "1d"  # GDELT window
    limit: int = 30
    min_score: int = 0  # Hacker News points threshold
    fetch_text: bool = True
    enabled: bool = True


@dataclass(frozen=True)
class NotifySettings:
    macos: bool = True
    ntfy_topic: str = ""
    ntfy_server: str = "https://ntfy.sh"
    digest: bool = True  # announce a finished daily digest


@dataclass(frozen=True)
class NewsSettings:
    rsshub_base: str = ""
    embedding_model: str = ""
    digest_model: str = "general"
    digest_lang: str = "ru"
    digest_clusters: int = 12
    cluster_threshold: float = 0.75
    cluster_window_hours: float = 72.0
    dedup_threshold: float = 0.8
    max_text_fetch: int = 40
    max_resolve: int = 20
    host_delay: float = 1.0
    embed_backfill: int = 200
    retention_days: int = 90
    notify: NotifySettings = field(default_factory=NotifySettings)


@dataclass(frozen=True)
class NewsConfig:
    settings: NewsSettings
    sources: tuple[SourceSpec, ...]

    def enabled_sources(self) -> list[SourceSpec]:
        return [s for s in self.sources if s.enabled]


@dataclass(frozen=True)
class WatchTopic:
    name: str
    keywords: tuple[str, ...] = ()
    threshold: float = 0.6
    notify: bool = True

    def embed_text(self) -> str:
        return "; ".join([self.name, *self.keywords])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "keywords": list(self.keywords),
            "threshold": self.threshold,
            "notify": self.notify,
        }


def _coerce(cls: type, raw: dict[str, Any], where: str) -> Any:
    known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{where}: unknown keys {', '.join(unknown)}")
    return cls(**raw)


def load_news_config(path: Path | None = None) -> NewsConfig:
    path = path or default_paths().sources
    raw: dict[str, Any] = {}
    if path.exists():
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    settings_raw = dict(raw.get("settings") or {})
    notify = _coerce(NotifySettings, dict(raw.get("notify") or {}), "[notify]")
    settings = replace(_coerce(NewsSettings, settings_raw, "[settings]"), notify=notify)
    sources: list[SourceSpec] = []
    seen: set[str] = set()
    for index, item in enumerate(raw.get("source") or []):
        spec = _coerce(SourceSpec, dict(item), f"[[source]] #{index + 1}")
        if spec.kind not in SOURCE_KINDS:
            raise ValueError(
                f"[[source]] {spec.name!r}: kind must be one of {', '.join(SOURCE_KINDS)}"
            )
        if spec.name in seen:
            raise ValueError(f"[[source]] {spec.name!r} is defined twice")
        seen.add(spec.name)
        sources.append(spec)
    return NewsConfig(settings=settings, sources=tuple(sources))


# ── Watchlists ──────────────────────────────────────────────────────────

_WATCH_HEADER = """\
# News watchlist: topics to follow. Managed by `codeagents news watch`, the
# news_watch agent tool and the GUI feed («Лента»); hand edits are fine too.
# Started as a copy of registry/news/watchlists.toml (the shipped default).
#
# A new article matches a topic when one of its keywords occurs in the title
# or text (case-insensitive), or when its embedding is at least `threshold`
# cosine-similar to the topic (name + keywords). `notify = true` sends a macOS
# notification (and ntfy, if configured in sources.toml) for new matches.
"""


def _parse_topic(raw: dict[str, Any], where: str) -> WatchTopic:
    name = str(raw.get("name") or "").strip()
    if not name:
        raise ValueError(f"{where}: topic name is required")
    keywords = raw.get("keywords") or []
    if isinstance(keywords, str):
        keywords = [keywords]
    unknown = sorted(set(raw) - {"name", "keywords", "threshold", "notify"})
    if unknown:
        raise ValueError(f"{where}: unknown keys {', '.join(unknown)}")
    return WatchTopic(
        name=name,
        keywords=tuple(str(k).strip() for k in keywords if str(k).strip()),
        threshold=float(raw.get("threshold", 0.6)),
        notify=bool(raw.get("notify", True)),
    )


def _resolve(path: Path | None, seed: Path | None) -> tuple[Path, Path | None]:
    if path is None:
        paths = default_paths()
        return paths.watchlists, paths.watchlists_seed
    return path, seed


def ensure_watchlists(path: Path, seed: Path | None) -> Path | None:
    """The file to read: the user's ``path``, created from ``seed`` (the
    shipped default) if it does not exist yet. None when neither exists."""
    if path.exists():
        return path
    if seed is None or not seed.exists() or seed.resolve() == path.resolve():
        return None
    try:
        text = seed.read_text(encoding="utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return seed  # read-only data dir: use the default as is
    return path


def load_watchlists(path: Path | None = None, *, seed: Path | None = None) -> list[WatchTopic]:
    """Topics from the user's watchlist ``path`` (default: ``default_paths()``),
    seeded from ``seed`` on first use."""
    path, seed = _resolve(path, seed)
    source = ensure_watchlists(path, seed)
    if source is None:
        return []
    with source.open("rb") as handle:
        raw = tomllib.load(handle)
    return [
        _parse_topic(dict(item), f"[[topic]] #{i + 1}")
        for i, item in enumerate(raw.get("topic") or [])
    ]


def _toml_str(value: str) -> str:
    # JSON string escapes are valid TOML basic-string escapes.
    return json.dumps(value, ensure_ascii=False)


def dump_watchlists(topics: list[WatchTopic]) -> str:
    parts = [_WATCH_HEADER]
    for topic in topics:
        keywords = ", ".join(_toml_str(k) for k in topic.keywords)
        parts.append(
            "\n[[topic]]\n"
            f"name = {_toml_str(topic.name)}\n"
            f"keywords = [{keywords}]\n"
            f"threshold = {float(topic.threshold)!r}\n"
            f"notify = {'true' if topic.notify else 'false'}\n"
        )
    return "".join(parts)


def save_watchlists(topics: list[WatchTopic], path: Path | None = None) -> None:
    path = path or default_paths().watchlists
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dump_watchlists(topics), encoding="utf-8")
    os.replace(tmp, path)


def parse_keywords(value: Any) -> tuple[str, ...]:
    """Accept a list or a comma/newline-separated string of keywords."""
    if value is None:
        return ()
    if isinstance(value, str):
        items = value.replace("\n", ",").split(",")
    elif isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        raise ValueError("keywords must be a list or a comma-separated string")
    out: list[str] = []
    for item in items:
        word = item.strip()
        if word and word.lower() not in {k.lower() for k in out}:
            out.append(word)
    return tuple(out)


def upsert_topic(
    topic: WatchTopic, path: Path | None = None, *, seed: Path | None = None
) -> list[WatchTopic]:
    path, seed = _resolve(path, seed)
    topics = [t for t in load_watchlists(path, seed=seed) if t.name.lower() != topic.name.lower()]
    topics.append(topic)
    save_watchlists(topics, path)
    return topics


def remove_topic(name: str, path: Path | None = None, *, seed: Path | None = None) -> bool:
    path, seed = _resolve(path, seed)
    topics = load_watchlists(path, seed=seed)
    kept = [t for t in topics if t.name.lower() != name.strip().lower()]
    if len(kept) == len(topics):
        return False
    save_watchlists(kept, path)
    return True


__all__ = [
    "NewsConfig",
    "NewsPaths",
    "NewsSettings",
    "NotifySettings",
    "SOURCE_KINDS",
    "SourceSpec",
    "WatchTopic",
    "default_paths",
    "dump_watchlists",
    "ensure_watchlists",
    "load_news_config",
    "load_watchlists",
    "parse_keywords",
    "remove_topic",
    "save_watchlists",
    "upsert_topic",
]
