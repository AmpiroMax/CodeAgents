"""``codeagents jobs list|run|exec|log|install|uninstall``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from typing import Any


def register_jobs_cli(subparsers: Any) -> None:
    jobs = subparsers.add_parser("jobs", help="Scheduled jobs (registry/jobs.toml).")
    sub = jobs.add_subparsers(dest="jobs_command", required=True)

    listing = sub.add_parser("list", help="Jobs with schedule, last run and next run.")
    listing.add_argument("--json", action="store_true")

    run = sub.add_parser("run", help="Start every due job (what launchd calls).")
    run.add_argument("--wait", action="store_true",
                     help="Run due jobs in this process, one after another.")
    run.add_argument("--job", action="append", default=[], metavar="NAME",
                     help="Only consider this job (repeatable).")
    run.add_argument("--force", action="store_true",
                     help="Run the selected jobs now even if not due (with --job: also disabled).")
    run.add_argument("--dry-run", action="store_true", help="Show what would run.")

    execute = sub.add_parser("exec", help="Run one job now, in the foreground.")
    execute.add_argument("name")

    log = sub.add_parser("log", help="Show the tail of a job's log.")
    log.add_argument("name")
    log.add_argument("-n", "--lines", type=int, default=40)

    install = sub.add_parser(
        "install",
        help="Install the launchd agent (~/Library/LaunchAgents/com.codeagents.jobs.plist).",
    )
    install.add_argument("--interval", type=int, default=900, help="Seconds between runs (900).")
    install.add_argument("--print", action="store_true", help="Only print the plist.")
    sub.add_parser("uninstall", help="Unload and remove the launchd agent.")

    jobs.set_defaults(run=run_jobs_cli)


def _short(value: str | None) -> str:
    if not value:
        return "-"
    try:
        return datetime.fromisoformat(value).strftime("%m-%d %H:%M")
    except ValueError:
        return value


def run_jobs_cli(args: argparse.Namespace) -> None:
    from codeagents.jobs import launchd
    from codeagents.jobs.runner import (
        default_paths,
        describe_jobs,
        execute_job,
        load_jobs,
        run_due,
        tail_log,
    )
    from codeagents.platform.filelock import LockBusyError

    paths = default_paths()
    command = args.jobs_command
    if command == "list":
        rows = describe_jobs(paths)
        agent = launchd.agent_status()
        if args.json:
            print(json.dumps({"jobs": rows, "launchd": agent}, ensure_ascii=False, indent=2))
            return
        if not rows:
            print(f"no jobs in {paths.jobs_file}")
        for row in rows:
            state = "off" if not row["enabled"] else (row["last_status"] or "never ran")
            print(f"{row['name']:<22} {row['schedule']:<20} {state:<9} "
                  f"last {_short(row['last_started']):<12} next {_short(row['next_run'])}")
            print(f"  {row['command']}")
        if agent["loaded"]:
            state = "loaded"
        else:
            state = "installed, not loaded" if agent["installed"] else "not installed"
        print(f"launchd agent: {state} ({agent['plist']})")
    elif command == "run":
        try:
            actions = run_due(paths, wait=args.wait, only=args.job or None, force=args.force,
                              dry_run=args.dry_run)
        except LockBusyError:
            print("jobs: another `jobs run` is active; skipped.")
            return
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for action in actions:
            detail = ", ".join(f"{k}={v}" for k, v in action.items() if k not in {"job", "action"})
            print(f"{stamp} {action.get('job')}: {action.get('action', action.get('status'))}"
                  + (f" ({detail})" if detail else ""))
        if args.dry_run and not actions:
            print("nothing due")
    elif command == "exec":
        job = next((j for j in load_jobs(paths.jobs_file) if j.name == args.name), None)
        if job is None:
            print(f"unknown job {args.name!r}", file=sys.stderr)
            raise SystemExit(2)
        result = execute_job(job, paths)
        print(json.dumps(result, ensure_ascii=False))
        if result.get("status") not in {"ok", "busy"}:
            raise SystemExit(1)
    elif command == "log":
        text = tail_log(paths, args.name, args.lines)
        print(text or f"(no log yet: {paths.log_file(args.name)})")
    elif command == "install":
        if args.print:
            import plistlib

            sys.stdout.write(plistlib.dumps(launchd.build_plist(interval=args.interval)).decode())
            return
        out = launchd.install(interval=args.interval)
        print(f"installed {out['plist']} (every {args.interval} s); loaded: {out['loaded']}")
        print("Tip: wake the Mac for night jobs with "
              "`sudo pmset repeat wakeorpoweron MTWRFSU 01:55:00`.")
    elif command == "uninstall":
        out = launchd.uninstall()
        print(("removed " if out["removed"] else "not installed: ") + out["plist"])


__all__ = ["register_jobs_cli", "run_jobs_cli"]
