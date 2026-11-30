"""Search the workspace index and recall earlier chat messages."""

from __future__ import annotations

from typing import Any

from codeagents.core.workspace import Workspace


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing required string field: {key}")
    return value


def search_code(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Use vectors when available and fall back to text while a local chat is running."""
    from codeagents.core.config import load_app_config
    from codeagents.core.runtime.model_usage import BackgroundEmbeddingDeferred
    from codeagents.core.runtime.providers.base import RuntimeErrorWithHint
    from codeagents.core.runtime.providers.registry import warm_embedding_runtime
    from codeagents.rag.workspace_index import WorkspaceIndexer

    query = _require_str(args, "query")
    k = max(1, min(int(args.get("k", 8)), 50))
    scope = str(args.get("scope", "workspace")).lower()
    base_root = workspace.root
    cfg = load_app_config()
    embedding_model = cfg.runtime.embedding_model or None
    indexer = WorkspaceIndexer(base_root)
    embedder = None
    embedding_error: str | None = None
    try:
        embedder = warm_embedding_runtime(cfg)
    except Exception as exc:
        embedding_error = f"runtime not available: {exc}"
    try:
        results = indexer.search(
            query,
            semantic=embedder is not None,
            embedding_client=embedder,
            embedding_model=embedding_model,
            limit=k,
        )
    except BackgroundEmbeddingDeferred:
        results = indexer.search(query, limit=k)
    except RuntimeErrorWithHint as exc:
        embedding_error = str(exc)
        results = indexer.search(query, semantic=False, limit=k)

    if scope == "current_dir" and workspace.cwd and workspace.cwd != workspace.root:
        try:
            sub = workspace.cwd.relative_to(workspace.root).as_posix()
        except ValueError:
            sub = ""
        if sub:
            results = [r for r in results if r.path.startswith(sub + "/") or r.path == sub]

    payload: dict[str, Any] = {
        "query": query,
        "scope": scope,
        "results": [
            {
                "path": r.path,
                "kind": r.kind,
                "score": round(r.score, 4),
                "start_line": r.start_line,
                "end_line": r.end_line,
                "name": r.name,
                "preview": r.preview,
            }
            for r in results
        ],
    }
    if embedding_error:
        payload["embedding_error"] = embedding_error
    return payload


def recall_chat(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Surface old messages from the active chat through ``ChatEmbeddingStore``.

    The chat directory is resolved from ``workspace.chat_id`` (set by the
    agent at the start of every turn) and the global chats root.
    """

    from codeagents.rag.chat_embeddings import ChatEmbeddingStore
    from codeagents.stores.chat import default_chats_dir
    from codeagents.core.config import load_app_config
    from codeagents.core.runtime.providers.registry import warm_embedding_runtime

    query = _require_str(args, "query")
    k = max(1, min(int(args.get("k", 5)), 20))
    chat_id = (workspace.chat_id or "").strip()
    if not chat_id:
        return {"error": "no active chat", "hits": []}
    chat_dir = (workspace.chat_store_root or default_chats_dir()) / chat_id
    if not chat_dir.is_dir():
        return {"hits": [], "note": "chat folder missing"}

    cfg = load_app_config()
    try:
        embedder = warm_embedding_runtime(cfg)
    except Exception as exc:
        return {"hits": [], "embedding_error": str(exc)}

    store = ChatEmbeddingStore(chat_dir)
    hits = store.recall(
        query,
        embedding_client=embedder,
        embedding_model=cfg.runtime.embedding_model,
        k=k,
    )
    return {
        "query": query,
        "hits": [
            {
                "score": round(h.score, 4),
                "role": h.role,
                "message_index": h.message_index,
                "preview": h.preview,
                "text": h.text,
            }
            for h in hits
        ],
    }
