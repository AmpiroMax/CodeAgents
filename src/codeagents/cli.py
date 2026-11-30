from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, TypeVar

from codeagents.bench.nightly import add_nightly_arguments, run_from_args as run_nightly_from_args
from codeagents.core.config import PROJECT_ROOT, load_app_config
from codeagents.jobs.cli import register_jobs_cli
from codeagents.news.cli import register_news_cli
from codeagents.observability.inference_log import InferenceLogger
from codeagents.core.runtime.service import LocalModelService, RegisteredModel
from codeagents.core.runtime.openai_client import RuntimeErrorWithHint
from codeagents.core.runtime.providers import (
    ProviderRegistry,
    RoutedRuntime,
    embedding_runtime,
)
from codeagents.core.runtime.router import ModelRouter
from codeagents.core.schemas import BatchInferenceRequest, Chat, InferenceRequest


def _command(
    subparsers: Any, name: str, help_text: str, handler: Callable[..., None], *positional: str,
) -> argparse.ArgumentParser:
    """Pass parsed arguments to a leaf command's handler."""
    parser = subparsers.add_parser(name, help=help_text)

    def run(args: argparse.Namespace) -> None:
        options = vars(args).copy()
        del options["command"], options["run"]
        arguments = [options.pop(key) for key in positional]
        handler(*arguments, **options)

    parser.set_defaults(run=run)
    return parser


def main() -> None:
    parser = argparse.ArgumentParser(prog="codeagents")
    subparsers = parser.add_subparsers(dest="command", required=True)

    _command(subparsers, "models", "List configured model profiles.", list_models)
    _command(subparsers, "runtime", "List models of every configured inference provider.", check_runtime)
    _command(subparsers, "tools", "List configured tools and MCP providers.", list_tools)

    for command, help_text in (("ask", "Ask the local general agent."), ("chat", "Alias for ask.")):
        question = subparsers.add_parser(command, help=help_text)
        question.add_argument("prompt", nargs="?", default="", help="User prompt.")
        question.add_argument("--model", default=None, help="Model profile key or model name.")
        audio_help = (
            "Attach a recording (wav/mp3/m4a/ogg/webm/flac/aiff); repeatable. "
            "Sent natively to models that can listen (see docs/audio.md)."
        ) if command == "ask" else None
        question.add_argument("--audio", action="append", default=[], metavar="FILE", help=audio_help)

    audio_caps_parser = _command(
        subparsers, "audio-caps", "Show which models can listen to audio (no model is loaded).", audio_caps, "models",
    )
    audio_caps_parser.add_argument(
        "models", nargs="*", help="Model profile keys or names (default: configured models)."
    )

    index_parser = _command(
        subparsers, "index", "Build a lightweight workspace index.", index_workspace, "path",
    )
    index_parser.add_argument("path", nargs="?", default=".", type=Path, help="Workspace path.")
    index_parser.add_argument("--json", dest="print_json", action="store_true", help="Print full JSON index.")
    index_parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Also build semantic embeddings using the configured runtime.",
    )

    search_parser = _command(
        subparsers, "search", "Search the workspace index.", search_workspace, "query",
    )
    search_parser.add_argument("query", help="Search query.")
    search_parser.add_argument("--workspace", default=".", type=Path, help="Workspace root.")
    search_parser.add_argument("--semantic", action="store_true", help="Use semantic vector search.")
    search_parser.add_argument("--limit", type=int, default=10, help="Maximum results.")
    search_parser.add_argument("--json", dest="print_json", action="store_true", help="Print JSON results.")

    tool_parser = _command(
        subparsers, "tool", "Call a local tool by name.", call_tool, "name", "arguments",
    )
    tool_parser.add_argument("name", help="Tool name.")
    tool_parser.add_argument(
        "arguments",
        nargs="?",
        default="{}",
        help="JSON object with tool arguments.",
    )
    tool_parser.add_argument("--workspace", default=".", type=Path, help="Workspace root.")

    code_parser = _command(
        subparsers, "code", "Ask the coding model about a workspace.", ask_code, "prompt",
    )
    code_parser.add_argument("prompt", help="Coding prompt.")
    code_parser.add_argument("--workspace", default=".", type=Path, help="Workspace root.")
    code_parser.add_argument("--fast", action="store_true", help="Use the fast coding profile.")

    serve_parser = subparsers.add_parser("serve", help="Run the local chat/tool HTTP API.")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    serve_parser.add_argument("--port", type=int, default=8765, help="Bind port.")
    serve_parser.add_argument("--workspace", default=".", help="Workspace root.")
    serve_parser.add_argument(
        "--gui-dir",
        default=None,
        type=Path,
        help="Optional directory with built web UI (index.html + assets) served at /ui/.",
    )

    for command, help_text, request_help, handler in (
        ("infer", "Run one structured inference request.", "JSON request or path to request JSON.", infer),
        ("infer-batch", "Run batch structured inference.", "JSON request or path to batch JSON.", infer_batch),
    ):
        inference = _command(subparsers, command, help_text, handler, "request")
        inference.add_argument("request", help=request_help)

    registry = _command(subparsers, "model-registry", "List registered local models.", model_registry)
    registry.add_argument("--json", dest="print_json", action="store_true", help="Print JSON.")

    model_start_parser = subparsers.add_parser("model-start", help="Start a model backend wrapper.")
    model_start_parser.add_argument("model", help="Registered model or local llama.cpp profile key.")
    model_start_parser.add_argument("--api-port", type=int, default=8765, help="App API port for managed llama.cpp.")

    model_download_parser = subparsers.add_parser("model-download", help="Download model weights.")
    model_download_parser.add_argument("model", help="Registered model key.")
    model_download_parser.add_argument("--output-dir", default=None, help="Where to store weights.")

    model_register_parser = subparsers.add_parser("model-register", help="Add a model to registry.")
    model_register_parser.add_argument("key")
    model_register_parser.add_argument("--runtime-model", required=True)
    model_register_parser.add_argument("--display-name", default="")
    model_register_parser.add_argument("--backend", default="ollama")
    model_register_parser.add_argument("--profile", default="general")
    model_register_parser.add_argument("--weights-path", default="")
    model_register_parser.add_argument("--source", default="")
    model_register_parser.add_argument("--notes", default="")

    inference_logs_parser = subparsers.add_parser("inference-logs", help="Print inference log tail.")
    inference_logs_parser.add_argument("--limit", type=int, default=20)

    bench_parser = subparsers.add_parser("bench", help="Agent regression suite (bench/tasks).")
    bench_subparsers = bench_parser.add_subparsers(dest="bench_command", required=True)
    nightly_parser = bench_subparsers.add_parser(
        "nightly",
        help="Run every task against local models; report regressions vs the previous night.",
    )
    add_nightly_arguments(nightly_parser)
    # The old prompt-only benchmark read evals/local_agent_eval.jsonl, which is gone.
    benchmark_parser = subparsers.add_parser("benchmark", help="Alias for `bench nightly`.")
    add_nightly_arguments(benchmark_parser)

    secrets_parser = subparsers.add_parser(
        "secrets", help="Manage API keys (move them into the macOS Keychain)."
    )
    secrets_sub = secrets_parser.add_subparsers(dest="secrets_command", required=True)
    migrate_parser = secrets_sub.add_parser(
        "migrate",
        help=(
            "Move plaintext keys from config/local.toml into the Keychain and replace "
            "them with keychain:<service>/<account> references."
        ),
    )
    migrate_parser.add_argument(
        "--dry-run", action="store_true", help="Only list what would be moved."
    )
    migrate_parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "local.toml",
        help="Config file to migrate (default: config/local.toml).",
    )
    migrate_parser.add_argument(
        "--service", default="codeagents", help="Keychain service name (default: codeagents)."
    )

    register_news_cli(subparsers)
    register_jobs_cli(subparsers)

    args = parser.parse_args()

    if hasattr(args, "run"):
        args.run(args)
    elif args.command in {"ask", "chat"}:
        if not args.prompt and not args.audio:
            parser.error("a prompt or --audio is required")
        ask(args.prompt, model_key=args.model, audio=[Path(item) for item in args.audio])
    elif args.command == "serve":
        from codeagents.surfaces.http.server import serve

        serve(
            host=args.host,
            port=args.port,
            workspace=Path(args.workspace),
            gui_dir=args.gui_dir,
        )
    elif args.command == "model-start":
        service = LocalModelService()
        if service.llama_profile(args.model) is None:
            result = service.start(args.model)
        else:
            # A short-lived CLI cannot own an app-scoped child.
            import httpx
            from codeagents.surfaces.http.auth import server_token

            token = server_token()
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            with httpx.Client(trust_env=False, timeout=100) as client:
                try:
                    response = client.post(
                        f"http://127.0.0.1:{args.api_port}/inference/start",
                        json={"model": args.model}, headers=headers,
                    )
                except httpx.HTTPError as exc:
                    parser.exit(1, f"Cannot reach the CodeAgents app API: {exc}\n")
                if response.is_error:
                    parser.exit(1, f"Model start failed ({response.status_code}): {response.text}\n")
                result = response.json()
        _print_json(result)
    elif args.command == "model-download":
        output_dir = Path(args.output_dir) if args.output_dir else None
        _print_json(LocalModelService().download(args.model, output_dir=output_dir))
    elif args.command == "model-register":
        fields = vars(args) | {"display_name": args.display_name or args.key}
        model = RegisteredModel.from_raw(args.key, fields)
        _print_json(LocalModelService().register_model(model).__dict__)
    elif args.command == "inference-logs":
        _print_json(InferenceLogger().tail(args.limit))
    elif args.command in {"bench", "benchmark"}:
        raise SystemExit(run_nightly_from_args(args))
    elif args.command == "secrets" and args.secrets_command == "migrate":
        sys.exit(secrets_migrate(args.config, service=args.service, dry_run=args.dry_run))


def secrets_migrate(path: Path, *, service: str, dry_run: bool) -> int:
    from codeagents.core.secret_migration import migrate_secrets

    if sys.platform != "darwin" and not dry_run:
        print("The macOS Keychain is not available on this platform.", file=sys.stderr)
        return 1
    try:
        report = migrate_secrets(path, service=service, dry_run=dry_run)
    except (OSError, ValueError) as exc:
        print(f"secrets migrate: {exc}", file=sys.stderr)
        return 1
    print(f"Config: {report.path}")
    if report.already_refs:
        print("Already in the Keychain: " + ", ".join(report.already_refs))
    if not report.planned:
        print("No plaintext keys found.")
    elif dry_run:
        print(f"Would move {len(report.planned)} key(s) to Keychain service '{service}':")
        for entry in report.planned:
            print(f"  {entry.account}  ->  keychain:{service}/{entry.account}")
        print("Run again without --dry-run to apply.")
    else:
        for name in report.migrated:
            print(f"  moved {name}")
        for name, reason in report.failed:
            print(f"  NOT moved {name}: {reason}", file=sys.stderr)
    for name in report.insecure_tls:
        print(
            f"Warning: {name} = false disables TLS certificate checks; prefer adding the "
            "corporate CA to the system trust store.",
            file=sys.stderr,
        )
    return 1 if report.failed else 0


def list_models() -> None:
    config = load_app_config()
    for key, model in config.models.items():
        print(f"{key}: {model.name} [{model.role}], ctx={model.context_tokens}")
        if model.notes:
            print(f"  {model.notes}")


def check_runtime() -> None:
    config = load_app_config()
    registry = ProviderRegistry(config)
    for provider_id in config.provider_ids():
        provider = registry.get(provider_id)
        pc = provider.config
        print(f"[{provider_id}] {pc.kind} {pc.base_url} ({pc.locality})")
        try:
            models = provider.list_models()
        except RuntimeErrorWithHint as exc:
            print(f"  {exc}")
            continue
        if not models:
            print("  Reachable, but it did not report any models.")
            continue
        for model in models:
            print(f"  {model}")


def list_tools() -> None:
    from codeagents.tools import NATIVE_TOOL_SPECS, ToolRegistry, register_native_specs

    registry = ToolRegistry()
    register_native_specs(registry, NATIVE_TOOL_SPECS)
    for tool in registry.list(include_disabled=True):
        status = "enabled" if tool.enabled else "disabled"
        print(f"{tool.name}: {tool.kind}, {tool.permission}, {status}")
        if tool.description:
            print(f"  {tool.description}")


AUDIO_ASK_SYSTEM_PROMPT = (
    "You are a helpful assistant. Audio attached to the user's message is a recording "
    "you can hear: answer about what is said in it. Reply in the user's language."
)


def ask(prompt: str, *, model_key: str | None, audio: list[Path] | None = None) -> None:
    config = load_app_config()
    model = ModelRouter(config).for_task(model_key) if model_key else config.model(None)
    runtime = RoutedRuntime(config)
    from codeagents.core.modes.prompts import resolve_prompt

    with ExitStack() as resources:
        if audio:
            from codeagents.core.audio import AudioError
            from codeagents.core.chat_attachments import save_workspace_audio
            from codeagents.core.schemas import SystemMessage, TextContent, UserMessage

            caps = runtime.audio_caps(model)
            if not caps.can_listen:
                print(
                    f"note: '{model.name}' cannot listen to audio ({caps.source}); it only gets a "
                    "text placeholder. Pick an audio model with --model (see `codeagents audio-caps`).",
                    file=sys.stderr,
                )
            # The recordings are normalized into a throwaway workspace, not the cwd.
            workspace = resources.enter_context(tempfile.TemporaryDirectory(prefix="codeagents-ask-"))
            content: list = [TextContent(text=prompt)] if prompt else []
            try:
                for path in audio:
                    clip = save_workspace_audio(Path(workspace), path)
                    print(f"audio: {clip.name}, {clip.duration_s:.1f} s", file=sys.stderr)
                    content.append(clip)
            except AudioError as exc:
                print(f"audio: {exc}", file=sys.stderr)
                raise SystemExit(2) from exc
            chat = Chat(
                messages=[
                    SystemMessage(index=0, content=[TextContent(text=AUDIO_ASK_SYSTEM_PROMPT)]),
                    UserMessage(index=1, content=content),
                ],
                meta={"workspace": workspace},
            )
        else:
            chat = Chat.from_prompt(prompt, system=resolve_prompt("agent", model.name))
        try:
            answer = runtime.chat(model=model, chat=chat)
        except RuntimeErrorWithHint as exc:
            print(str(exc))
            return
    print(answer)


def audio_caps(models: list[str]) -> None:
    from codeagents.core.audio import audio_family

    config = load_app_config()
    router = ModelRouter(config)
    runtime = RoutedRuntime(config)
    profiles = [router.for_task(name) for name in models] or list(config.models.values())
    if not models:
        known = {profile.name for profile in profiles}
        try:
            installed = runtime.list_models()
        except RuntimeErrorWithHint:
            installed = []
        profiles += [
            router.for_task(name)
            for name in installed
            if name not in known and audio_family(name) is not None
        ]
    for profile in profiles:
        caps = runtime.audio_caps(profile)
        limit = "whole recordings" if caps.max_clip_s is None else f"clips <= {caps.max_clip_s:g} s"
        verdict = f"listens ({limit})" if caps.can_listen else "no audio"
        provider = profile.provider or config.runtime.default_provider
        print(f"{profile.name} [{provider}]: {verdict} — source: {caps.source}")


def ask_code(prompt: str, *, workspace: Path, fast: bool) -> None:
    from codeagents.core.orchestrator import AgentCore

    agent = AgentCore.from_workspace(workspace)
    task = "fast" if fast else "code"
    try:
        answer = agent.chat(prompt, task=task)
    except RuntimeErrorWithHint as exc:
        print(str(exc))
        return
    print(answer)


def call_tool(name: str, arguments_json: str, *, workspace: Path) -> None:
    arguments = json.loads(arguments_json)
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    from codeagents.core.orchestrator import AgentCore

    agent = AgentCore.from_workspace(workspace)
    result = agent.call_tool(name, arguments)
    _print_json(result.result)


def index_workspace(path: Path, *, print_json: bool, embeddings: bool = False) -> None:
    from codeagents.observability.audit import AuditLog
    from codeagents.rag.workspace_index import build_index, index_summary

    index = _with_embeddings(
        build_index, path, option="embeddings", enabled=embeddings,
        warning="Embedding index skipped",
    )
    AuditLog(Path(index.root) / ".codeagents" / "audit.jsonl").record(
        tool_name="index",
        permission="read_only",
        arguments={"path": str(path)},
        result_summary=f"Indexed {len(index.files)} files",
        confirmation_required=False,
    )
    if print_json:
        print(index.to_json())
    else:
        summary = index_summary(Path(index.root))
        languages = summary.get("languages", {})
        print(f"Indexed {len(index.files)} files under {index.root}")
        for language, count in sorted(languages.items()):
            print(f"  {language}: {count}")
        for field in ("symbols", "chunks", "embedded_chunks"):
            print(f"  {field}: {summary.get(field, 0)}")


def search_workspace(
    query: str,
    *,
    workspace: Path,
    semantic: bool,
    limit: int,
    print_json: bool,
) -> None:
    from codeagents.rag.workspace_index import search_index

    results = _with_embeddings(
        search_index, workspace, query, option="semantic", enabled=semantic,
        warning="Semantic search unavailable", limit=limit,
    )
    if print_json:
        _print_json([result.__dict__ for result in results])
        return
    for result in results:
        location = f"{result.path}:{result.start_line}-{result.end_line}"
        label = f" {result.name}" if result.name else ""
        print(f"{location} [{result.kind}{label}] score={result.score:.3f}")
        if result.preview:
            print(f"  {result.preview}")


_Result = TypeVar("_Result")


def _with_embeddings(
    operation: Callable[..., _Result], *args: object, option: str, enabled: bool,
    warning: str, **kwargs: object,
) -> _Result:
    config = load_app_config()
    runtime = embedding_runtime(config) if enabled else None
    try:
        return operation(
            *args, **kwargs, **{option: enabled},
            embedding_client=runtime,
            embedding_model=config.runtime.embedding_model if enabled else None,
        )
    except RuntimeErrorWithHint as exc:
        if not enabled:
            raise
        print(f"{warning}: {exc}")
        return operation(*args, **kwargs)


def infer(request_ref: str) -> None:
    _run_inference(request_ref, batch=False)


def infer_batch(request_ref: str) -> None:
    _run_inference(request_ref, batch=True)


def _run_inference(request_ref: str, *, batch: bool) -> None:
    schema = BatchInferenceRequest if batch else InferenceRequest
    request = schema.model_validate(_load_json_arg(request_ref))
    service = LocalModelService()
    response = service.batch(request) if batch else service.infer(request)
    print(response.model_dump_json(indent=2, exclude_none=True))


def model_registry(*, print_json: bool) -> None:
    models = LocalModelService().list_models()
    if print_json:
        _print_json([model.__dict__ for model in models])
        return
    for model in models:
        print(f"{model.key}: {model.runtime_model} [{model.backend}] profile={model.profile}")
        if model.notes:
            print(f"  {model.notes}")


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _load_json_arg(value: str) -> dict:
    path = Path(value)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


if __name__ == "__main__":
    main()
