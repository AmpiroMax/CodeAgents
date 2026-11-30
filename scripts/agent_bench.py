#!/usr/bin/env python3
"""Run end-to-end agent tasks against local models through the real harness.

Each (task, model) pair gets a fresh empty workspace and one user message in
``agent`` mode; tool confirmations are auto-approved (run the whole script
under ``sandbox-exec`` — see ``--sandbox`` — so approved shell commands can
only write inside the output directory). A run stops when the model finishes,
or at ``--max-tool-calls`` / ``--max-minutes``.

    .venv/bin/python scripts/agent_bench.py --tasks pacman,tetris \
        --models qwen3.6:27b-coding-nvfp4,gpt-oss:20b --out bench/run1 --sandbox

Outputs per run: ``<out>/<task>/<model>/workspace/`` (what the agent built),
``events.jsonl`` (compact transcript), ``result.json`` (metrics + checks).
``<out>/summary.json`` and ``<out>/summary.md`` aggregate everything.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

TASKS: dict[str, dict[str, str]] = {
    "pacman-sfml": {
        "kind": "cpp",
        "prompt": (
            "Write a small playable Pac-Man in C++17 using SFML 2.6 on this Mac, in main.cpp. "
            "Use shapes, no assets. Arrow keys, wall collisions, pellets, power pellets, two ghosts, "
            "vulnerable ghosts, lives, win/loss and R to restart; score/lives may go in the window title. "
            "Implement a deterministic --self-test without opening a window that exercises real game logic, "
            "including a wall, eating a pellet, and reset. Build with clang++ -std=c++17 -F/Library/Frameworks "
            "main.cpp -framework sfml-graphics -framework sfml-window -framework sfml-system "
            "-Wl,-rpath,/Library/Frameworks -o pacman and run ./pacman --self-test. "
            "Avoid running the interactive game in the shell. Keep it compact, verify and finish."
        ),
    },
    "pacman": {
        "kind": "game",
        "prompt": (
            "Сделай в текущей папке браузерную игру Pac-Man: index.html и отдельный "
            "JavaScript-файл, без внешних библиотек, CDN и сборщиков — игра должна "
            "запускаться простым открытием index.html в браузере. Требования: лабиринт "
            "со стенами, точки и энергетайзеры, Pac-Man управляется стрелками, минимум "
            "2 призрака с разным поведением, после энергетайзера призраки на время "
            "становятся уязвимыми и их можно съесть, счёт и жизни, экраны победы и "
            "проигрыша, рестарт по клавише. Проверь JavaScript на синтаксические ошибки "
            "(`node --check`). В конце кратко напиши, что сделано и как запустить."
        ),
    },
    "tetris": {
        "kind": "game",
        "prompt": (
            "Сделай в текущей папке браузерный Тетрис: index.html и отдельный "
            "JavaScript-файл, без внешних библиотек, CDN и сборщиков — игра должна "
            "запускаться простым открытием index.html в браузере. Требования: поле "
            "10×20, все 7 фигур, вращение, движение влево/вправо, мягкое и жёсткое "
            "падение, удаление заполненных линий, счёт, уровень и скорость растут, "
            "превью следующей фигуры, пауза, game over и рестарт. Проверь JavaScript на "
            "синтаксические ошибки (`node --check`). В конце кратко напиши, что сделано и "
            "как запустить."
        ),
    },
    "dexterous": {
        "kind": "research",
        "prompt": (
            "Найди в интернете свежие (2024–2026) научные статьи по dexterous manipulation "
            "— ловкой манипуляции объектами роботизированными многопалыми руками. Отбери "
            "5–8 самых значимых работ и прочитай хотя бы 3 из них (PDF: аннотация, метод, "
            "результаты). Напиши обзор в файл report.md в текущей папке: для каждой статьи "
            "— название, авторы, год, ссылка, решаемая задача, метод, ключевые результаты, "
            "ограничения; в конце — сравнительная таблица и общие тренды направления. "
            "Не задавай уточняющих вопросов, действуй сам. В конце кратко перечисли, что "
            "нашёл и где лежит отчёт."
        ),
    },
}

CHROME = (
    Path.home()
    / "Library/Caches/ms-playwright/chromium-1223/chrome-mac-arm64"
    / "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
)


@dataclass
class RunResult:
    task: str
    model: str
    stop_reason: str = ""
    wall_seconds: float = 0.0
    first_model_event_seconds: float | None = None
    first_text_seconds: float | None = None
    tool_calls: int = 0
    tool_counts: dict[str, int] = field(default_factory=dict)
    tool_errors: int = 0
    rejected_unknown_tools: int = 0
    llm_requests: int = 0
    max_prompt_tokens: int = 0
    completion_tokens: int = 0
    elisions: int = 0
    summaries: int = 0
    runtime_errors: int = 0
    final_text: str = ""
    files: list[dict[str, Any]] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def installed_models() -> set[str]:
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=30)
    except Exception:
        return set()
    names = set()
    for line in out.stdout.splitlines()[1:]:
        if line.strip():
            names.add(line.split()[0])
    return names


def ollama_stop(model: str) -> None:
    subprocess.run(["ollama", "stop", model], capture_output=True, text=True, timeout=60)


def run_one(task: str, model: str, out_dir: Path, max_tool_calls: int, max_minutes: float) -> RunResult:
    from codeagents.core.orchestrator import AgentCore
    from codeagents.core.routing import submit_confirmation
    from codeagents.core.schemas import Chat, TextContent, UserMessage
    from codeagents.core.stream_events import stream_event_to_json
    from codeagents.core.workspace import Workspace

    run_dir = out_dir / task / slug(model)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    ws_dir = run_dir / "workspace"
    ws_dir.mkdir(parents=True)
    agent = AgentCore(workspace=Workspace.from_path(ws_dir))
    chat = Chat(
        id=f"bench-{task}-{slug(model)}"[:64].replace(".", "-"),
        messages=[UserMessage(index=0, content=[TextContent(text=TASKS[task]["prompt"])])],
        meta={"mode": "agent"},
    )
    result = RunResult(task=task, model=model)
    events_q: queue.Queue = queue.Queue(maxsize=10_000)
    stop_flag = threading.Event()

    def worker() -> None:
        gen = agent.complete_chat_stream(chat, task=model)
        try:
            for event in gen:
                if stop_flag.is_set():
                    break
                row = stream_event_to_json(event)
                if row.get("type") == "tool_pending":
                    submit_confirmation(str(row.get("decision_id", "")), True)
                events_q.put(row)
        except Exception as exc:  # surface crashes in the transcript
            events_q.put({"type": "error", "message": f"harness crash: {exc!r}"})
        finally:
            gen.close()
            events_q.put({"type": "__end__"})

    started = time.monotonic()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    deadline = started + max_minutes * 60
    text_buf: list[str] = []
    last_text = ""
    last_progress = 0.0
    thinking_chars = 0
    with (run_dir / "events.jsonl").open("w", encoding="utf-8") as log:

        def emit(row: dict[str, Any]) -> None:
            row = {"t": round(time.monotonic() - started, 1), **row}
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()

        def flush_text() -> None:
            nonlocal last_text
            if text_buf:
                last_text = "".join(text_buf)
                emit({"type": "text", "content": last_text[-4000:]})
                text_buf.clear()

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                result.stop_reason = "time_limit"
                break
            try:
                row = events_q.get(timeout=min(remaining, 30))
            except queue.Empty:
                continue
            etype = row.get("type")
            if etype == "__end__":
                result.stop_reason = result.stop_reason or "ended"
                break
            if result.first_model_event_seconds is None and etype in {
                "delta", "thinking", "tool_call_start", "tool_call_delta", "tool_call"
            }:
                result.first_model_event_seconds = round(time.monotonic() - started, 3)
                emit({"type": "generation_started", "event": etype})
            if etype == "delta":
                if result.first_text_seconds is None:
                    result.first_text_seconds = round(time.monotonic() - started, 3)
                text_buf.append(str(row.get("content", "")))
                continue
            if etype == "thinking":
                thinking_chars += len(row.get("content") or "")
                now = time.monotonic()
                if now - last_progress >= 30:
                    emit({"type": "thinking_progress", "total_chars": thinking_chars})
                    last_progress = now
                continue
            if etype in ("tool_call_start", "tool_call_delta"):
                continue
            flush_text()
            if etype == "tool_call":
                result.tool_calls += 1
                name = str(row.get("name", ""))
                result.tool_counts[name] = result.tool_counts.get(name, 0) + 1
                emit({"type": "tool_call", "name": name, "arguments": str(row.get("arguments", ""))[:1500]})
            elif etype == "tool_result":
                res = str(row.get("result", ""))
                if '"error"' in res[:200]:
                    result.tool_errors += 1
                if "unknown_tool" in res[:200]:
                    result.rejected_unknown_tools += 1
                emit({"type": "tool_result", "name": row.get("name"), "result": res[:1500]})
                if result.tool_calls >= max_tool_calls:
                    result.stop_reason = "tool_limit"
                    break
            elif etype == "context_usage":
                result.llm_requests += 1
                result.max_prompt_tokens = max(result.max_prompt_tokens, int(row.get("prompt_tokens", 0) or 0))
                result.completion_tokens += int(row.get("completion_tokens", 0) or 0)
                emit(row)
            elif etype == "notice":
                msg = str(row.get("message", ""))
                result.elisions += "elided" in msg
                result.summaries += "collapsed" in msg
                emit(row)
            elif etype == "error":
                result.runtime_errors += 1
                emit(row)
            elif etype == "done":
                result.stop_reason = str(row.get("stop_reason", "completed"))
                emit(row)
            else:
                emit(row)
        flush_text()

    stop_flag.set()
    result.wall_seconds = round(time.monotonic() - started, 1)
    if thread.is_alive():
        # Abort an in-flight generation so the next run gets the GPU.
        ollama_stop(model)
        thread.join(timeout=120)
    result.final_text = last_text[-3000:]
    result.files = list_files(ws_dir)
    result.checks = check_task(task, ws_dir, run_dir)
    (run_dir / "result.json").write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    agent.shutdown()
    return result


def list_files(root: Path) -> list[dict[str, Any]]:
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".codeagents" not in p.parts and "node_modules" not in p.parts:
            files.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size})
    return files[:200]


def check_task(task: str, ws: Path, run_dir: Path) -> dict[str, Any]:
    kind = TASKS[task]["kind"]
    checks: dict[str, Any] = {}
    if kind == "cpp":
        return check_sfml_game(ws, run_dir)
    if kind == "game":
        js_files = [p for p in ws.rglob("*.js") if "node_modules" not in p.parts]
        html = sorted(ws.rglob("index.html"), key=lambda p: len(p.parts))
        checks["index_html"] = str(html[0].relative_to(ws)) if html else None
        checks["js_files"] = len(js_files)
        checks["js_lines"] = sum(len(p.read_text(errors="replace").splitlines()) for p in js_files)
        syntax_errors = []
        for p in js_files:
            out = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True, timeout=60)
            if out.returncode != 0:
                syntax_errors.append({"file": str(p.relative_to(ws)), "error": out.stderr.strip()[-500:]})
        checks["js_syntax_ok"] = not syntax_errors and bool(js_files)
        checks["js_syntax_errors"] = syntax_errors
        # Chrome cannot start inside sandbox-exec (it brings its own seatbelt
        # sandbox); grade screenshots in a separate pass in that case.
        if html and CHROME.exists() and not os.environ.get("CODEAGENTS_BENCH_SANDBOXED"):
            checks.update(browser_smoke(html[0], run_dir))
    else:
        report = ws / "report.md"
        if report.exists():
            text = report.read_text(errors="replace")
            checks["report_words"] = len(text.split())
            checks["report_links"] = len(set(re.findall(r"https?://[^\s)\]>]+", text)))
            checks["arxiv_refs"] = len(set(re.findall(r"\d{4}\.\d{4,5}", text)))
            checks["has_table"] = "|---" in text or "| ---" in text
        else:
            checks["report_words"] = 0
    return checks


def check_sfml_game(ws: Path, run_dir: Path) -> dict[str, Any]:
    """Grade a fresh build, independent of any binary left by the agent."""
    checks = {"compiled": False, "self_test": False}
    if not (ws / "main.cpp").is_file():
        return {**checks, "error": "missing main.cpp"}
    # Require the same outer sandbox for the compiler and the generated binary.
    if not os.environ.get("CODEAGENTS_BENCH_SANDBOXED"):
        return {**checks, "error": "run the SFML benchmark with --sandbox"}
    binary = run_dir.resolve() / "graded-pacman"
    build = ["clang++", "-std=c++17", "-F/Library/Frameworks", "main.cpp",
             "-framework", "sfml-graphics", "-framework", "sfml-window",
             "-framework", "sfml-system", "-Wl,-rpath,/Library/Frameworks", "-o", str(binary)]
    for key, command, timeout in (("compiled", build, 60), ("self_test", [str(binary), "--self-test"], 10)):
        try:
            out = subprocess.run(command, cwd=ws, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {**checks, "error": str(exc)}
        checks[key] = out.returncode == 0
        if not checks[key]:
            return {**checks, "error": (out.stderr or out.stdout)[-1000:]}
    return checks


def browser_smoke(index_html: Path, run_dir: Path) -> dict[str, Any]:
    """Load the page headless, collect console errors and a screenshot."""
    shot = run_dir / "screenshot.png"
    profile = run_dir / ".chrome-profile"
    argv = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        f"--user-data-dir={profile}",
        "--window-size=1100,900",
        "--virtual-time-budget=4000",
        "--enable-logging=stderr",
        "--v=0",
        f"--screenshot={shot}",
        index_html.as_uri(),
    ]
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=90)
        logs = out.stderr
    except Exception as exc:
        return {"browser": f"failed: {exc}"}
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    console_errors = [
        line.strip()[-300:]
        for line in logs.splitlines()
        if "CONSOLE" in line and ("Uncaught" in line or "Error" in line)
    ]
    return {
        "screenshot": shot.name if shot.exists() else None,
        "console_errors": console_errors[:10],
    }


def write_summary(out_dir: Path, results: list[RunResult]) -> None:
    data = [asdict(r) for r in results]
    (out_dir / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "| task | model | stop | min | tools | tool errs | max prompt tok | checks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        c = r.checks
        if TASKS[r.task]["kind"] == "game":
            browser = c.get("browser") or {}
            check = (
                f"html={'✓' if c.get('index_html') else '✗'} "
                f"syntax={'✓' if c.get('js_syntax_ok') else '✗'} "
                f"js_lines={c.get('js_lines', 0)}"
            )
            if browser:
                check += (
                    f" js_exceptions={len(browser.get('exceptions', []))}"
                    f" reacts_to_keys={'✓' if browser.get('changed') else '✗'}"
                )
        elif TASKS[r.task]["kind"] == "cpp":
            check = f"compiled={c.get('compiled')} self_test={c.get('self_test')}"
        else:
            check = f"words={c.get('report_words', 0)} links={c.get('report_links', 0)} arxiv={c.get('arxiv_refs', 0)}"
        lines.append(
            f"| {r.task} | {r.model} | {r.stop_reason} | {r.wall_seconds / 60:.1f} | "
            f"{r.tool_calls} | {r.tool_errors} | {r.max_prompt_tokens} | {check} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sandbox_profile(out_dir: Path) -> Path:
    allowed = [out_dir, Path("/private/tmp"), Path("/private/var/folders"), REPO / ".codeagents",
               Path.home() / ".npm", Path.home() / "Library/Caches"]
    rules = "\n".join(f'  (subpath "{p.resolve() if p.exists() else p}")' for p in allowed)
    profile = out_dir / "sandbox.sb"
    profile.write_text(
        "(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write*\n"
        f"{rules}\n"
        '  (literal "/dev/null") (literal "/dev/zero") (regex #"^/dev/tty") (regex #"^/dev/fd/"))\n',
        encoding="utf-8",
    )
    return profile


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="pacman,tetris")
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tool-calls", type=int, default=150)
    ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--wait-for-models-hours", type=float, default=6,
                    help="Wait this long for models that are still downloading.")
    ap.add_argument("--sandbox", action="store_true", help="Re-exec under sandbox-exec.")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip (task, model) pairs that already have a result.json.")
    args = ap.parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.sandbox and not os.environ.get("CODEAGENTS_BENCH_SANDBOXED"):
        profile = sandbox_profile(out_dir)
        env = {**os.environ, "CODEAGENTS_BENCH_SANDBOXED": "1", "CODEAGENTS_BASH_SANDBOX": "0"}
        argv = [a for a in sys.argv if a != "--sandbox"]
        return subprocess.call(["sandbox-exec", "-f", str(profile), sys.executable, *argv], env=env)

    os.environ.setdefault("CODEAGENTS_DISABLE_MCP", "1")
    for key in ("NO_PROXY", "no_proxy"):
        os.environ[key] = ",".join(filter(None, [os.environ.get(key, ""), "localhost", "127.0.0.1"]))

    tasks = [t for t in args.tasks.split(",") if t]
    models = [m for m in args.models.split(",") if m]
    jobs = [(t, m) for t in tasks for m in models]  # task-major: every model gets task 1 first
    if args.skip_existing:
        jobs = [(t, m) for t, m in jobs if not (out_dir / t / slug(m) / "result.json").exists()]
    results: list[RunResult] = []
    wait_deadline = time.monotonic() + args.wait_for_models_hours * 3600
    while jobs:
        available = installed_models()
        job = next((j for j in jobs if j[1] in available), None)
        if job is None:
            if time.monotonic() > wait_deadline:
                print(f"giving up on models not installed: {sorted({m for _, m in jobs})}", flush=True)
                break
            time.sleep(60)
            continue
        jobs.remove(job)
        task, model = job
        print(f"[{time.strftime('%H:%M:%S')}] start {task} × {model}", flush=True)
        try:
            res = run_one(task, model, out_dir, args.max_tool_calls, args.max_minutes)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            res = RunResult(task=task, model=model, stop_reason=f"runner_error: {exc!r}")
        finally:
            ollama_stop(model)
        results.append(res)
        write_summary(out_dir, results)
        print(
            f"[{time.strftime('%H:%M:%S')}] done {task} × {model}: {res.stop_reason}, "
            f"{res.tool_calls} tools, {res.wall_seconds / 60:.1f} min, checks={res.checks}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
