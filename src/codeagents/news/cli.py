"""``codeagents news fetch|digest|watch|status|search|recluster``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def register_news_cli(subparsers: Any) -> None:
    news = subparsers.add_parser("news", help="News feeds: fetch, digests, watchlist.")
    sub = news.add_subparsers(dest="news_command", required=True)

    fetch = sub.add_parser("fetch", help="Fetch all enabled sources, dedupe, cluster, alert.")
    fetch.add_argument("--source", action="append", default=[], metavar="NAME",
                       help="Only this source (repeatable).")
    fetch.add_argument("--no-text", action="store_true",
                       help="Skip downloading article pages (feeds only).")
    fetch.add_argument("--no-embed", action="store_true", help="Skip embeddings and clustering.")
    fetch.add_argument("--no-notify", action="store_true", help="Do not send watchlist alerts.")
    fetch.add_argument("--json", action="store_true", help="Print the run report as JSON.")

    digest = sub.add_parser("digest", help="Build the daily or weekly digest (Markdown + HTML).")
    digest.add_argument("--period", choices=("day", "week"), default="day")
    digest.add_argument("--date", default=None, help="YYYY-MM-DD, today (default) or yesterday.")
    digest.add_argument("--no-llm", action="store_true",
                        help="Extractive digest without calling the model.")
    digest.add_argument("--no-notify", action="store_true")
    digest.add_argument("--print", action="store_true", help="Print the Markdown when done.")

    watch = sub.add_parser("watch", help="Manage the watchlist.")
    watch_sub = watch.add_subparsers(dest="watch_command", required=True)
    watch_sub.add_parser("list", help="List topics.")
    add = watch_sub.add_parser("add", help="Add or update a topic.")
    add.add_argument("name")
    add.add_argument("keywords", nargs="*", help="Keywords (or one comma-separated string).")
    add.add_argument("--threshold", type=float, default=None,
                     help="Embedding cosine threshold (default 0.6).")
    add.add_argument("--quiet", action="store_true", help="Match without notifications.")
    remove = watch_sub.add_parser("remove", help="Remove a topic.")
    remove.add_argument("name")

    status = sub.add_parser("status", help="Store size, last run, per-source health.")
    status.add_argument("--json", action="store_true")

    search = sub.add_parser("search", help="Search stored news.")
    search.add_argument("query")
    search.add_argument("--since", default="7d", help="24h, 7d, 2w or YYYY-MM-DD (default 7d).")
    search.add_argument("--lang", default=None)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--keyword-only", action="store_true")

    recl = sub.add_parser("recluster", help="Re-cluster recent stories with HDBSCAN.")
    recl.add_argument("--days", type=float, default=7.0)

    news.set_defaults(run=run_news_cli)


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def run_news_cli(args: argparse.Namespace) -> None:
    from codeagents.news.service import NewsService
    from codeagents.platform.filelock import LockBusyError

    service = NewsService()
    command = args.news_command
    if command == "fetch":
        from codeagents.news.pipeline import print_log, run_fetch

        kwargs: dict[str, Any] = {"only": args.source or None, "with_text": not args.no_text,
                                  "log": print_log}
        if args.no_embed:
            kwargs["embedder"] = None
        if args.no_notify:
            kwargs["notifier"] = None
        try:
            report = run_fetch(paths=service.paths, **kwargs)
        except LockBusyError:
            print("news: another fetch is running; skipped.", file=sys.stderr)
            return
        if args.json:
            _print_json(report)
            return
        errors = {k: v["error"] for k, v in report["sources"].items() if v.get("error")}
        print(
            f"fetched {report['fetched']} items: {report['new']} new "
            f"({report['wire_copies']} wire copies), {report['duplicates']} duplicates; "
            f"embedded {report['embedded']}; clusters {report['clusters']}; "
            f"alerts {report['alerts']}"
        )
        if report.get("embed_error"):
            print(f"embeddings: {report['embed_error']}")
        for name, error in errors.items():
            print(f"  {name}: {error}")
    elif command == "digest":
        from codeagents.news.digest import run_digest
        from codeagents.news.pipeline import print_log
        from codeagents.news.watch import build_notifier

        cfg = service.config()
        notifier = None
        if not args.no_notify and cfg.settings.notify.digest:
            notifier = build_notifier(cfg.settings.notify)
        result = run_digest(
            period=args.period,
            day=args.date,
            paths=service.paths,
            config=cfg,
            use_llm=not args.no_llm,
            notifier=notifier,
            log=print_log,
        )
        print(f"{result['key']}: {result['stories']} stories ({result['method']}"
              + (f", {result['model']}" if result["model"] else "") + ")")
        for ext, path in result["paths"].items():
            print(f"  {ext}: {path}")
        if args.print:
            print()
            print(open(result["paths"]["md"], encoding="utf-8").read())
    elif command == "watch":
        sub = args.watch_command
        if sub == "list":
            topics = service.watch_list()
            if not topics:
                print("(no topics) — add one: codeagents news watch add \"Local LLMs\" Ollama Qwen")
            for t in topics:
                bell = "" if t["notify"] else " [quiet]"
                print(f"{t['name']}{bell}: {', '.join(t['keywords']) or '(semantic only)'}"
                      f"  threshold={t['threshold']}")
            print(f"(file: {service.paths.watchlists})")
        elif sub == "add":
            keywords: Any = args.keywords
            if len(keywords) == 1 and "," in keywords[0]:
                keywords = keywords[0]
            out = service.watch_add(args.name, keywords, threshold=args.threshold,
                                    notify=False if args.quiet else None)
            print(("updated " if out["updated"] else "added ") + out["topic"]["name"])
        elif sub == "remove":
            if not service.watch_remove(args.name):
                print(f"no topic named {args.name!r}", file=sys.stderr)
                raise SystemExit(1)
            print(f"removed {args.name}")
    elif command == "status":
        info = service.status()
        if args.json:
            _print_json(info)
            return
        store = info["store"]
        print(f"store: {info['db']}")
        print(f"  {store['articles']} articles ({store['wire_copies']} wire copies), "
              f"{store['clusters']} clusters; last 24h: {store['last_24h']['articles']} articles "
              f"in {store['last_24h']['clusters']} stories")
        print(f"  embeddings: {info['embedding_model'] or 'none yet'}")
        if info["last_run"]:
            run = info["last_run"]
            print(f"  last fetch: {run.get('finished') or run.get('started')} — "
                  f"{run.get('new', 0)} new of {run.get('fetched', 0)}")
        print(f"  watchlist: {', '.join(info['watchlist']) or '(empty)'} "
              f"({info['watchlist_file']})")
        print("sources:")
        for s in info["sources"]:
            state = "off" if not s["enabled"] else (s["status"] or "never fetched")
            err = f" — {s['error']}" if s.get("error") else ""
            print(f"  {s['name']} [{s['kind']}]: {state}{err}")
    elif command == "search":
        out = service.search(args.query, since=args.since, lang=args.lang, limit=args.limit,
                             semantic=not args.keyword_only)
        print(f"mode: {out['mode']}, since {out['since']}")
        for row in out["results"]:
            print(f"- {row['published']}  {row['publisher']}: {row['title']}")
            print(f"  {row['url']}")
    elif command == "recluster":
        from codeagents.news.pipeline import run_recluster

        try:
            _print_json(run_recluster(paths=service.paths, days=args.days))
        except LockBusyError:
            print("news: a fetch is running; recluster skipped.", file=sys.stderr)


__all__ = ["register_news_cli", "run_news_cli"]
