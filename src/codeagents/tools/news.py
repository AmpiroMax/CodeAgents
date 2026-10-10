"""News tools: ``news_search``, ``news_digest``, ``news_watch``.

They read the local news store that ``codeagents news fetch`` fills (every
30 min once the scheduler is installed) — no web access at call time, so
they are fast and work offline. For breaking news newer than the last fetch,
or topics outside the configured feeds, the model should fall back to
``web_search`` with ``time_range``.

All three are READ_ONLY: they never touch workspace files. ``news_watch``
edits only the user's own watchlist (``.codeagents/news/watchlists.toml``,
seeded from ``registry/news/watchlists.toml``), which is app data, so it is
offered in ask mode too.
"""

from __future__ import annotations

from typing import Any

from codeagents.core.permissions import Permission
from codeagents.core.workspace import Workspace
from codeagents.tools._registry import ParamSpec, ToolRegistry, ToolSpec

DIGEST_MAX_CHARS = 9000
_EMPTY_HINT = (
    "The news store is empty: nothing has been fetched yet. Ask the user to run "
    "`codeagents news fetch` (or install the scheduler: `codeagents jobs install`). "
    "Meanwhile use web_search with time_range=day."
)

NEWS_SEARCH_SPEC = ToolSpec(
    name="news_search",
    kind="native",
    permission=Permission.READ_ONLY,
    description=(
        "Search news already collected from the configured feeds (RSS, Google News, Hacker "
        "News, GDELT; refreshed every 30 min). Keyword + semantic match, any language. Returns "
        "{results: [{title, url, publisher, published, lang, snippet, story_size}]}; "
        "story_size = how many articles cover the same story. Params: query (required), since "
        "(24h, 7d, 2w or YYYY-MM-DD; default 7d), lang (ru/en, optional), limit (default 10, "
        "max 30). Then web_fetch a url to read the article. Nothing found or need fresher "
        "news: web_search with time_range.\n\n"
        'Example: news_search {"query": "Qwen release", "since": "7d"}\n'
        'Example: news_search {"query": "ключевая ставка ЦБ", "since": "24h", "lang": "ru", '
        '"limit": 5}'
    ),
    params=(
        ParamSpec(name="query", description="What to look for: topic, names, keywords."),
        ParamSpec(
            name="since",
            description="Only news newer than this: 24h, 7d, 2w or YYYY-MM-DD. Default 7d.",
            required=False,
        ),
        ParamSpec(
            name="lang",
            description="Only articles in this language: ru or en.",
            required=False,
        ),
        ParamSpec(
            name="limit",
            type="integer",
            description="Maximum results. Default 10, max 30.",
            required=False,
        ),
    ),
)

NEWS_DIGEST_SPEC = ToolSpec(
    name="news_digest",
    kind="native",
    permission=Permission.READ_ONLY,
    description=(
        "Get the news digest: the day's (or week's) top stories ranked by how many outlets "
        "cover them and by the user's watchlist, with up to 3 bullets and source links per "
        "story. Returns {markdown, method, stories}. Params: date (YYYY-MM-DD, today or "
        "yesterday; default today), period (day or week; default day). If no digest was "
        "generated yet, a quick one (headlines and lead paragraphs) is built on the spot. "
        "Use it for 'what happened today/this week'; for one topic use news_search.\n\n"
        'Example: news_digest {"date": "today"}\n'
        'Example: news_digest {"period": "week", "date": "2026-10-05"}'
    ),
    params=(
        ParamSpec(
            name="date",
            description="Day of the digest: YYYY-MM-DD, today or yesterday. Default today.",
            required=False,
        ),
        ParamSpec(
            name="period",
            description="day (default) or week (the 7 days ending on date).",
            required=False,
            enum=("day", "week"),
        ),
    ),
)

NEWS_WATCH_SPEC = ToolSpec(
    name="news_watch",
    kind="native",
    permission=Permission.READ_ONLY,
    description=(
        "Manage the user's news watchlist: topics whose new articles trigger a notification "
        "and get priority in digests. action=list shows topics; action=add creates or updates "
        "one (name, keywords as a comma-separated string, optional threshold 0-1 for semantic "
        "matching, default 0.6; notify true/false); action=remove deletes one by name. Add a "
        "topic only when the user asks to follow or track something.\n\n"
        'Example: news_watch {"action": "list"}\n'
        'Example: news_watch {"action": "add", "name": "Robotics", "keywords": "humanoid, '
        'Figure AI, Unitree, робот", "threshold": 0.6, "notify": true}\n'
        'Example: news_watch {"action": "remove", "name": "Robotics"}'
    ),
    params=(
        ParamSpec(
            name="action",
            description="list, add or remove.",
            enum=("list", "add", "remove"),
        ),
        ParamSpec(name="name", description="Topic name (add / remove).", required=False),
        ParamSpec(
            name="keywords",
            description="add: comma-separated keywords in any language, e.g. 'Qwen, Ollama'.",
            required=False,
        ),
        ParamSpec(
            name="threshold",
            type="number",
            description="add: cosine similarity for semantic matches, 0-1 (default 0.6).",
            required=False,
        ),
        ParamSpec(
            name="notify",
            type="boolean",
            description="add: send notifications for new matches (default true).",
            required=False,
        ),
    ),
)

NEWS_TOOL_SPECS = (NEWS_SEARCH_SPEC, NEWS_DIGEST_SPEC, NEWS_WATCH_SPEC)


def _service():
    from codeagents.news.service import NewsService

    return NewsService()


def _limit(value: Any, default: int, maximum: int) -> int:
    try:
        return max(1, min(int(value), maximum))
    except (TypeError, ValueError):
        return default


def news_search(args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    if not query:
        return {"error": "query is required"}
    service = _service()
    if not service.has_data():
        return {"results": [], "note": _EMPTY_HINT}
    try:
        out = service.search(
            query,
            since=str(args.get("since") or "7d"),
            lang=(str(args.get("lang") or "").strip().lower() or None),
            limit=_limit(args.get("limit"), 10, 30),
        )
    except ValueError as exc:
        return {"error": str(exc)}
    if not out["results"]:
        out["note"] = (
            "No stored news matched. Try other words, a longer since (e.g. 30d), or "
            "web_search with time_range for news outside the configured feeds."
        )
    else:
        out["next"] = 'To read an article: web_fetch {"url": "<url>"}'
    return out


def news_digest(args: dict[str, Any]) -> dict[str, Any]:
    period = str(args.get("period") or "day").strip().lower()
    if period not in {"day", "week"}:
        return {"error": "period must be day or week"}
    day = str(args.get("date") or "today").strip() or "today"
    service = _service()
    if not service.has_data():
        return {"markdown": "", "note": _EMPTY_HINT}
    try:
        digest = service.digest(period=period, day=day)
        if digest is None:
            digest = service.quick_digest(period=period, day=day)
            digest["note"] = (
                "No model-written digest for this date yet; this one lists headlines and lead "
                "paragraphs. Summarise it for the user."
            )
    except ValueError as exc:
        return {"error": str(exc)}
    markdown = digest.get("markdown") or ""
    if len(markdown) > DIGEST_MAX_CHARS:
        cut = markdown[:DIGEST_MAX_CHARS]
        markdown = cut[: cut.rfind("\n## ")] if "\n## " in cut else cut
        digest["truncated"] = True
    digest["markdown"] = markdown
    for key in ("html_path", "path", "start_iso", "end_iso"):
        digest.pop(key, None)
    return digest


def news_watch(args: dict[str, Any]) -> dict[str, Any]:
    action = str(args.get("action") or "list").strip().lower()
    service = _service()
    try:
        if action == "list":
            return {"topics": service.watch_list()}
        name = str(args.get("name") or "").strip()
        if not name:
            return {"error": f"name is required for action={action}"}
        if action == "add":
            threshold = args.get("threshold")
            notify = args.get("notify")
            if isinstance(notify, str):
                notify = notify.strip().lower() in {"1", "true", "yes", "on"}
            out = service.watch_add(
                name,
                args.get("keywords"),
                threshold=float(threshold) if threshold not in (None, "") else None,
                notify=notify if notify is None else bool(notify),
            )
            out["note"] = "New matching articles will be flagged from the next fetch on."
            return out
        if action == "remove":
            removed = service.watch_remove(name)
            return {"removed": removed} if removed else {"error": f"no topic named {name!r}"}
    except ValueError as exc:
        return {"error": str(exc)}
    return {"error": "action must be list, add or remove"}


def register_news_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    registry.register(NEWS_SEARCH_SPEC, handler=news_search)
    registry.register(NEWS_DIGEST_SPEC, handler=news_digest)
    registry.register(NEWS_WATCH_SPEC, handler=news_watch)


__all__ = [
    "NEWS_DIGEST_SPEC",
    "NEWS_SEARCH_SPEC",
    "NEWS_TOOL_SPECS",
    "NEWS_WATCH_SPEC",
    "news_digest",
    "news_search",
    "news_watch",
    "register_news_tools",
]
