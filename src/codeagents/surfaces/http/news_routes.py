"""HTTP handlers for the GUI news feed («Лента») and the job scheduler.

Mixed into :class:`~codeagents.surfaces.http.server.AgentRequestHandler`;
the routes are registered in that module's route tables, so they share the
handler's host / origin checks.

GET  /news/status                      store + per-source health
GET  /news/clusters?since=&until=&limit=&lang=   ranked story clusters
GET  /news/digest?period=day|week&date=YYYY-MM-DD saved digest (or null)
GET  /news/digests                     available digests
GET  /news/watchlists                  topics (+ the user's watchlist file)
POST /news/watchlists                  {name, keywords, threshold?, notify?}
DELETE /news/watchlists/{name}
POST /news/fetch                       start a fetch in the background
POST /news/digest                      {period, date?, llm?} build in the background
GET  /jobs                             scheduled jobs + launchd agent state
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlsplit


class NewsRoutesMixin:
    """GET/POST/DELETE handlers; expects ``_respond`` / ``_payload`` / ``path``."""

    def _query(self) -> dict[str, str]:
        raw = parse_qs(urlsplit(self.path).query)  # type: ignore[attr-defined]
        return {k: v[0] for k, v in raw.items() if v}

    @staticmethod
    def _news():
        from codeagents.news.service import NewsService

        return NewsService()

    def _get_news_status(self) -> None:
        self._respond(self._news().status())  # type: ignore[attr-defined]

    def _get_news_clusters(self) -> None:
        q = self._query()
        try:
            limit = max(1, min(int(q.get("limit", "60")), 200))
        except ValueError:
            raise ValueError("limit must be an integer") from None
        out = self._news().clusters(
            since=q.get("since") or "24h",
            until=q.get("until") or None,
            limit=limit,
            lang=q.get("lang") or None,
        )
        self._respond(out)  # type: ignore[attr-defined]

    def _get_news_digest(self) -> None:
        q = self._query()
        period = q.get("period", "day")
        if period not in {"day", "week"}:
            raise ValueError("period must be day or week")
        service = self._news()
        digest = service.digest(period=period, day=q.get("date") or None)
        out = {"digest": digest, "available": service.digests()[:60]}
        self._respond(out)  # type: ignore[attr-defined]

    def _get_news_digests(self) -> None:
        self._respond({"digests": self._news().digests()})  # type: ignore[attr-defined]

    def _get_news_watchlists(self) -> None:
        service = self._news()
        topics = service.watch_list()
        # The user's file under .codeagents/news/, not the shipped default.
        self._respond({"topics": topics, "file": str(service.paths.watchlists)})  # type: ignore[attr-defined]

    def _post_news_watchlists(self) -> None:
        payload: dict[str, Any] = self._payload  # type: ignore[attr-defined]
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Missing required string field: name")
        threshold = payload.get("threshold")
        if threshold is not None and not isinstance(threshold, (int, float)):
            raise ValueError("threshold must be a number")
        notify = payload.get("notify")
        if notify is not None and not isinstance(notify, bool):
            raise ValueError("notify must be a boolean")
        out = self._news().watch_add(
            name, payload.get("keywords"), threshold=threshold, notify=notify
        )
        self._respond(out)  # type: ignore[attr-defined]

    def _delete_news_watchlist(self, name: str) -> None:
        if not self._news().watch_remove(name):
            error = f"no topic named {name!r}"
            self._respond_error(HTTPStatus.NOT_FOUND, error)  # type: ignore[attr-defined]
            return
        self._respond({"removed": name})  # type: ignore[attr-defined]

    def _post_news_fetch(self) -> None:
        from codeagents.news.service import fetch_unless_running, start_background

        self._respond(start_background("fetch", fetch_unless_running))  # type: ignore[attr-defined]

    def _post_news_digest(self) -> None:
        from codeagents.news.digest import run_digest
        from codeagents.news.service import start_background

        payload: dict[str, Any] = self._payload  # type: ignore[attr-defined]
        period = payload.get("period", "day")
        if period not in {"day", "week"}:
            raise ValueError("period must be day or week")
        day = payload.get("date")
        if day is not None and not isinstance(day, str):
            raise ValueError("date must be a string (YYYY-MM-DD)")
        use_llm = payload.get("llm", True) is not False
        self._respond(  # type: ignore[attr-defined]
            start_background("digest", run_digest, period=period, day=day, use_llm=use_llm)
        )

    def _get_jobs(self) -> None:
        from codeagents.jobs.launchd import agent_status
        from codeagents.jobs.runner import describe_jobs

        out = {"jobs": describe_jobs(), "launchd": agent_status()}
        self._respond(out)  # type: ignore[attr-defined]


__all__ = ["NewsRoutesMixin"]
