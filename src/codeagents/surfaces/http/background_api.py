"""HTTP endpoints of the GUI's «Фоновые задачи» panel.

Scheduled jobs (the user's ``.codeagents/jobs/jobs.toml``, see
:mod:`codeagents.jobs.manage`):

* ``GET    /jobs`` — jobs with status, last / next run, plus the launchd
  agent (also read by the news feed);
* ``POST   /jobs`` — ``{name, command, every | cron, description?, timeout?,
  max_delay?, cwd?, env?, enabled?}``; 400 with ``field`` on a bad value,
  409 when the name is taken;
* ``PATCH  /jobs/{name}`` — any of those fields (the name cannot change);
* ``DELETE /jobs/{name}`` — 409 while the job runs;
* ``POST   /jobs/{name}/run`` — start now, detached, under the scheduler's
  lock (409 when already running);
* ``POST   /jobs/{name}/stop`` — SIGTERM, then SIGKILL, the job's process
  group; recorded as ``stopped`` (409 when not running);
* ``GET    /jobs/{name}/log?lines=N`` — tail of the job's log;
* ``GET    /jobs/scheduler`` / ``POST /jobs/scheduler {installed, interval?}``
  — the launchd agent that runs ``codeagents jobs run``.

Agent background processes (``bash`` with ``background: true``, every chat;
:data:`codeagents.tools.processes.PROCESS_MANAGER` of this server):

* ``GET  /processes`` — command, chat, status, ports, start, last line;
* ``GET  /processes/{id}/log?lines=N``;
* ``POST /processes/{id}/kill``.

Starting a process is left to agents; user-made background work is a job.
Agents get no tool for these endpoints, and like every endpoint they need
the API token. Mixed into
:class:`~codeagents.surfaces.http.server.AgentRequestHandler`; routes are in
that module's route tables.
"""

from __future__ import annotations

import threading
import time
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from codeagents.jobs.manage import JobError

MAX_PROCESS_LOG_LINES = 2000
_TITLE_TTL = 30.0
_titles: dict[str, tuple[float, str | None]] = {}
_titles_lock = threading.Lock()


class BackgroundApiMixin:
    """Handlers for ``/jobs*`` and ``/processes*``."""

    # ── helpers ────────────────────────────────────────────────────────

    def _lines_param(self, default: int, maximum: int) -> int:
        raw = (parse_qs(urlsplit(self.path).query).get("lines") or [""])[0]  # type: ignore[attr-defined]
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            raise ValueError("lines must be an integer") from None
        return max(1, min(value, maximum))

    def _jobs_call(self, fn: Callable[[], dict[str, Any]], status: HTTPStatus = HTTPStatus.OK) -> None:
        try:
            body = fn()
        except JobError as exc:
            self._send_json(exc.payload(), status=HTTPStatus(exc.status))  # type: ignore[attr-defined]
            self._log_request(  # type: ignore[attr-defined]
                self.command,  # type: ignore[attr-defined]
                getattr(self, "_payload", {}),
                exc.status,
                self._req_started,  # type: ignore[attr-defined]
                error=exc.code,
            )
            return
        self._respond(body, status)  # type: ignore[attr-defined]

    # ── jobs ───────────────────────────────────────────────────────────

    def _get_jobs(self) -> None:
        from codeagents.jobs import launchd
        from codeagents.jobs.runner import default_paths, describe_jobs

        paths = default_paths()
        rows = describe_jobs(paths)
        self._respond(  # type: ignore[attr-defined]
            {
                "jobs": rows,
                "running": sum(1 for row in rows if row["running"]),
                "launchd": launchd.agent_status(),
                "file": str(paths.jobs_file),
            }
        )

    def _post_jobs(self) -> None:
        from codeagents.jobs import manage

        payload: dict[str, Any] = self._payload  # type: ignore[attr-defined]
        self._jobs_call(lambda: {"job": manage.add_job(None, payload)}, HTTPStatus.CREATED)

    def _patch_job(self, name: str) -> None:
        from codeagents.jobs import manage

        payload: dict[str, Any] = self._payload  # type: ignore[attr-defined]
        if not payload:
            raise ValueError("nothing to change")
        self._jobs_call(lambda: {"job": manage.update_job(None, name, payload)})

    def _delete_job(self, name: str) -> None:
        from codeagents.jobs import manage

        def remove() -> dict[str, Any]:
            manage.remove_job(None, name)
            return {"deleted": name}

        self._jobs_call(remove)

    def _post_job_run(self, name: str) -> None:
        from codeagents.jobs import manage

        def run() -> dict[str, Any]:
            started = manage.start_job(None, name)
            return {**started, "job": manage.get_job_row(None, name)}

        self._jobs_call(run)

    def _post_job_stop(self, name: str) -> None:
        from codeagents.jobs import manage

        def stop() -> dict[str, Any]:
            out = manage.stop_job(None, name)
            return {**out, "job": manage.get_job_row(None, name)}

        self._jobs_call(stop)

    def _get_job_log(self, name: str) -> None:
        from codeagents.jobs import manage

        lines = self._lines_param(200, manage.MAX_LOG_LINES)
        self._jobs_call(lambda: manage.job_log(None, name, lines))

    def _get_jobs_scheduler(self) -> None:
        from codeagents.jobs import launchd

        self._respond(launchd.agent_status())  # type: ignore[attr-defined]

    def _post_jobs_scheduler(self) -> None:
        from codeagents.jobs import launchd

        payload: dict[str, Any] = self._payload  # type: ignore[attr-defined]
        installed = payload.get("installed")
        if not isinstance(installed, bool):
            raise ValueError("installed must be true or false")
        interval = payload.get("interval")
        if interval is not None and (isinstance(interval, bool) or not isinstance(interval, int)):
            raise ValueError("interval must be a number of seconds")
        try:
            if installed:
                current = launchd.agent_status().get("interval")
                launchd.install(interval=interval or current or launchd.DEFAULT_INTERVAL)
            else:
                launchd.uninstall()
        except RuntimeError as exc:
            self._respond_coded(  # type: ignore[attr-defined]
                HTTPStatus.INTERNAL_SERVER_ERROR, "scheduler_error", str(exc)
            )
            return
        self._respond(launchd.agent_status())  # type: ignore[attr-defined]

    # ── agent background processes ─────────────────────────────────────

    def _chat_title(self, chat_id: str | None) -> str | None:
        if not chat_id:
            return None
        now = time.monotonic()
        with _titles_lock:
            cached = _titles.get(chat_id)
        if cached and now - cached[0] < _TITLE_TTL:
            return cached[1]
        try:
            chat = self.chat_store.load(chat_id)  # type: ignore[attr-defined]
            title = str((chat.meta or {}).get("title") or "") or None
        except Exception:
            title = None
        with _titles_lock:
            _titles[chat_id] = (now, title)
        return title

    def _process_row(self, proc: Any) -> dict[str, Any]:
        row = proc.snapshot()
        row["chat_title"] = self._chat_title(row["chat_id"])
        return row

    def _find_process(self, proc_id: str) -> Any:
        from codeagents.tools.processes import PROCESS_MANAGER

        proc = PROCESS_MANAGER.get(proc_id)
        if proc is None:
            self._respond_coded(  # type: ignore[attr-defined]
                HTTPStatus.NOT_FOUND, "process_not_found", f"no background process {proc_id!r}"
            )
        return proc

    def _get_processes(self) -> None:
        from codeagents.tools.processes import PROCESS_MANAGER

        rows = [self._process_row(p) for p in PROCESS_MANAGER.list()]
        rows.sort(key=lambda r: r["started"] or "", reverse=True)  # newest first
        rows.sort(key=lambda r: not r["running"])  # running ones on top
        self._respond(  # type: ignore[attr-defined]
            {"processes": rows, "running": sum(1 for r in rows if r["running"])}
        )

    def _get_process_log(self, proc_id: str) -> None:
        from codeagents.tools.processes import _tail_text

        proc = self._find_process(proc_id)
        if proc is None:
            return
        lines = self._lines_param(200, MAX_PROCESS_LOG_LINES)
        self._respond(  # type: ignore[attr-defined]
            {
                "id": proc.id,
                "status": proc.status,
                "running": proc.running,
                "log": _tail_text(proc.log_path, lines, max_chars=200_000),
                "path": str(proc.log_path),
            }
        )

    def _post_process_kill(self, proc_id: str) -> None:
        from codeagents.tools.processes import PROCESS_MANAGER

        proc = self._find_process(proc_id)
        if proc is None:
            return
        PROCESS_MANAGER.kill(proc.id)
        self._respond({"process": self._process_row(proc)})  # type: ignore[attr-defined]


__all__ = ["BackgroundApiMixin"]
