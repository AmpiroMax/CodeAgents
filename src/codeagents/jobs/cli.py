"""``codeagents jobs list|run|exec|log|add|edit|remove|enable|disable|start|stop|install|uninstall``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from typing import Any


def _schedule_args(parser: argparse.ArgumentParser, *, required: bool) -> None:
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--every", metavar="DURATION", help="Interval, e.g. 30m, 2h, 1d.")
    group.add_argument("--cron", metavar="EXPR",
                       help='5-field cron in local time, e.g. "30 7 * * *" or "0 8 * * mon".')


def _job_args(parser: argparse.ArgumentParser) -> None:
    # ``dest`` must not be "command": that is the top-level subcommand.
    parser.add_argument("--command", "-c", dest="job_command", help="Shell command line to run.")
    parser.add_argument("--description", "-d", help="One line about the job.")
    parser.add_argument("--timeout", metavar="DURATION",
                        help='Kill the job after this long (default 1h; "0" = never).')
    parser.add_argument("--max-delay", metavar="DURATION",
                        help='Skip a cron run caught up later than this ("none" to clear).')
    parser.add_argument("--require-ac", choices=("yes", "no"),
                        help="Hold the job back while the Mac runs on battery.")
    parser.add_argument("--catchup-before", metavar="HH:MM",
                        help='A late (caught-up) run starts only before this time ("none" to clear).')
    parser.add_argument("--catchup-idle", metavar="DURATION",
                        help='...or once the user has been idle this long, e.g. 30m ("none" to clear).')
    parser.add_argument("--cwd", help="Working directory (relative to the repo).")
    parser.add_argument("--env", action="append", default=None, metavar="KEY=VALUE",
                        help="Environment variable (repeatable).")


def register_jobs_cli(subparsers: Any) -> None:
    jobs = subparsers.add_parser("jobs", help="Scheduled jobs (.codeagents/jobs/jobs.toml).")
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

    add = sub.add_parser("add", help="Add a job.")
    add.add_argument("name", help="Unique slug: letters, digits, '-', '_', '.'.")
    _job_args(add)
    _schedule_args(add, required=True)
    add.add_argument("--disabled", action="store_true", help="Add it switched off.")

    edit = sub.add_parser("edit", help="Change a job (only the options given).")
    edit.add_argument("name")
    _job_args(edit)
    _schedule_args(edit, required=False)

    remove = sub.add_parser("remove", help="Remove a job with its log and state.")
    remove.add_argument("name")
    for verb, text in (("enable", "Switch a job on."), ("disable", "Switch a job off."),
                       ("start", "Run a job now in the background (like the scheduler)."),
                       ("stop", "Stop a running job (SIGTERM, then SIGKILL).")):
        sub.add_parser(verb, help=text).add_argument("name")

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


def _spec(args: argparse.Namespace) -> dict[str, Any]:
    """Options given on the command line → fields for :func:`manage.build_item`."""
    spec: dict[str, Any] = {}
    if getattr(args, "job_command", None) is not None:
        spec["command"] = args.job_command
    for key in ("description", "timeout", "cwd", "every", "cron"):
        value = getattr(args, key, None)
        if value is not None:
            spec[key] = value
    if getattr(args, "max_delay", None) is not None:
        spec["max_delay"] = None if args.max_delay.lower() in {"none", ""} else args.max_delay
    for key in ("catchup_before", "catchup_idle"):
        value = getattr(args, key, None)
        if value is not None:
            spec[key] = None if value.lower() in {"none", ""} else value
    if getattr(args, "require_ac", None) is not None:
        spec["require_ac"] = args.require_ac == "yes"
    if getattr(args, "env", None) is not None:
        env: dict[str, str] = {}
        for pair in args.env:
            key, sep, value = pair.partition("=")
            if not sep:
                raise SystemExit(f"--env expects KEY=VALUE, got {pair!r}")
            env[key.strip()] = value
        spec["env"] = env
    return spec


def _print_row(row: dict[str, Any]) -> None:
    print(f"{row['name']:<22} {row['schedule']:<20} {row['status']:<9} "
          f"last {_short(row['last_started']):<12} next {_short(row['next_run'])}")
    print(f"  {row['command']}")


def _manage(args: argparse.Namespace, paths: Any) -> None:
    from codeagents.jobs import manage

    command = args.jobs_command
    name = args.name
    if command == "add":
        spec = {"name": name, **_spec(args), "enabled": not args.disabled}
        row = manage.add_job(paths, spec)
        print(f"added {name} to {paths.jobs_file}")
        _print_row(row)
    elif command == "edit":
        spec = _spec(args)
        if not spec:
            raise manage.JobError("nothing to change: give at least one option")
        _print_row(manage.update_job(paths, name, spec))
    elif command in {"enable", "disable"}:
        _print_row(manage.set_enabled(paths, name, command == "enable"))
    elif command == "remove":
        manage.remove_job(paths, name)
        print(f"removed {name}")
    elif command == "start":
        out = manage.start_job(paths, name)
        print(f"started {name} (pid {out['pid']}); log: {paths.log_file(name)}")
    elif command == "stop":
        out = manage.stop_job(paths, name)
        print(f"stopped {name}" + (" (killed)" if out.get("forced") else ""))


def run_jobs_cli(args: argparse.Namespace) -> None:
    from codeagents.jobs import launchd
    from codeagents.jobs.manage import JobError
    from codeagents.jobs.runner import (
        default_paths,
        describe_jobs,
        execute_job,
        find_job,
        run_due,
        tail_log,
    )
    from codeagents.platform.filelock import LockBusyError

    paths = default_paths()
    command = args.jobs_command
    if command in {"add", "edit", "remove", "enable", "disable", "start", "stop"}:
        try:
            _manage(args, paths)
        except JobError as exc:
            print(f"jobs {command}: {exc.message}", file=sys.stderr)
            raise SystemExit(2 if exc.status < 500 else 1) from None
        return
    if command == "list":
        rows = describe_jobs(paths)
        agent = launchd.agent_status()
        if args.json:
            print(json.dumps({"jobs": rows, "launchd": agent, "file": str(paths.jobs_file)},
                             ensure_ascii=False, indent=2))
            return
        if not rows:
            print(f"no jobs in {paths.jobs_file}")
        for row in rows:
            _print_row(row)
        if agent["loaded"]:
            state = "loaded"
        else:
            state = "installed, not loaded" if agent["installed"] else "not installed"
        print(f"jobs file: {paths.jobs_file}")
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
        job = find_job(paths, args.name)
        if job is None:
            print(f"unknown job {args.name!r}", file=sys.stderr)
            raise SystemExit(2)
        result = execute_job(job, paths)
        print(json.dumps(result, ensure_ascii=False))
        if result.get("status") not in {"ok", "busy", "stopped"}:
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
