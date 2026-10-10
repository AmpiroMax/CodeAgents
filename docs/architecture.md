# Local Agent Architecture

## Goals

Build a local agent platform that can run on a MacBook M3 Max with 36 GB unified memory and use models that fit roughly within a 20 GB quantized footprint.

The first version focuses on:

- A local coding agent for repository work.
- A general local chat agent for everyday questions.
- Fast model swapping through OpenAI-compatible runtimes.
- MCP-backed integrations for tools that are already standardized in the ecosystem.

Speech and ASR are intentionally not implemented in the MVP.

## High-Level Shape

```mermaid
flowchart TD
    User[User] --> CLI[CLI_TUI]
    User --> ChatUI[Local_Chat_UI]
    CLI --> AgentAPI[Agent_API]
    ChatUI --> AgentAPI
    AgentAPI --> Router[Model_Router]
    Router --> Runtime[OpenAI_Compatible_Runtime]
    AgentAPI --> ToolRegistry[Tool_Registry]
    ToolRegistry --> MCPClient[MCP_Client]
    MCPClient --> MCPServers[MCP_Servers]
    ToolRegistry --> LocalTools[Local_Tools]
    LocalTools --> Workspace[Workspace]
    AgentAPI --> Index[Code_Index]
    Index --> Storage[Local_Storage]
    AgentAPI --> Audit[Audit_Log]
```

## Python source layout (post-honest-refactor, May 2026)

Only three files now live at the package root: `__init__.py`, `_version.py`,
`cli.py`. Everything else is owned by a subpackage:

```
src/codeagents/
├── cli.py                  CLI entry points (codeagents …)
├── bench/                  nightly regression suite (tasks in bench/tasks/)
├── capabilities/           skills, sub-agents, project instructions (AGENTS.md)
│   └── skills.py · subagents.py · project_instructions.py
├── core/                   agent core, runtime client, conversation, modes
│   ├── orchestrator.py     AgentCore + lifecycle / tool policy & dispatch
│   ├── loop/               the chat loop (complete_chat_stream), one module per stage
│   │   ├── driver.py       run_agent_loop: prepare → call → parse → run tools → decide
│   │   └── state.py · prepare.py · model_call.py · tool_calls.py · tool_exec.py · control.py
│   ├── routing.py          ConfirmationDecision, ToolCallResult, helpers
│   ├── permissions.py      Permission, WorkspaceApprovalStore, policy loader
│   ├── workspace.py        Workspace dataclass + change_root / change_cwd
│   ├── schemas.py          Pydantic chat schemas + FunctionSpec
│   ├── stream_events.py    NDJSON stream event union
│   ├── chat_attachments.py per-message attachment metadata
│   ├── config.py           AppConfig / ModelProfile / runtime settings
│   ├── audio.py · secrets.py · sessions.py
│   ├── runtime/            model router, services, provider gateway
│   │   ├── openai_client.py · router.py · service.py
│   │   └── providers/      base · openai_compat · ollama · anthropic · registry
│   ├── conversation/       per-turn helpers
│   │   ├── auto_recall.py · summarisation.py · policies.py
│   ├── budget/             token-budget machinery
│   │   ├── token_counter.py · params.py
│   └── modes/              ModeSpec + per-mode prompt resolver
│       └── prompts.py      reads registry/prompts/modes/<mode>.json
├── tools/                  single source of truth for native tools
│   ├── _registry.py        ToolSpec / ParamSpec / ToolRegistry
│   ├── _native_specs.py    descriptions + parameter schemas + permissions
│   ├── native_code.py      maps native tool names to handlers
│   ├── filesystem.py       read/write/edit/ls/grep/glob/rm
│   ├── shell.py · web.py · papers.py
│   ├── plans.py            create_plan / patch_plan / mark_step / list_plans
│   ├── workspace_ctl.py    cd, change_workspace
│   ├── sessions.py         list_sessions / read_session / send_to_session
│   ├── capabilities.py     use_skill / task
│   ├── lsp.py              5 narrow LSP lookup tools
│   ├── code_context.py     umbrella LSP+RAG context tool
│   ├── repo_map.py         ranked, token-budgeted repo outline (Aider-style)
│   ├── pdf.py · research.py · kg.py · rag.py
├── lsp/                    long-lived per-language LSP server pool
│   └── manager.py · session.py · diagnostics.py · config.py
├── rag/                    workspace + chat embeddings, background indexers
│   └── workspace_index.py · chat_embeddings.py
│   └── background_worker.py · kg_indexer.py
├── stores/                 chat / plan / research / KG / project persistence
│   └── chat.py · plan.py · research.py · kg.py · projects.py
├── observability/          audit + inference / runtime / request logs + metrics
│   └── audit.py · inference_log.py · request_log.py · runtime_log.py
│   └── metrics_sampler.py · resource_metrics.py · _jsonl.py
└── surfaces/
    ├── http/               server.py + router.py + runs.py + persistence.py (NDJSON streaming HTTP API)
    └── mcp/                server.py + adapter.py + bridge.py (MCP stdio)
```

Hard-deleted in this refactor (backups in `thirdparty/old_dumps/2026-05-07/`):

* `tools_native/` (back-compat shim)
* `modes/` (duplicate of `core.modes`)
* `mode_tools.py`, `system_prompts.py` (re-export shims)
* `lsp/integration.py` (legacy single-shot `lsp_query`)
* All formerly-flat modules (`agent.py`, `server.py`, `runtime.py`,
  `chat_store.py`, etc.) — now live inside their subpackages.

Single sources of truth:

* **Native tool descriptions / parameter schemas** —
  [`src/codeagents/tools/_native_specs.py`](../src/codeagents/tools/_native_specs.py).
  No more parallel TOML.
* **Mode definitions** —
  [`src/codeagents/core/modes/__init__.py`](../src/codeagents/core/modes/__init__.py).
  One entry per mode covers tool whitelist, permission filter and UI colour.
* **System prompts** —
  [`registry/prompts/modes/<mode>.json`](../registry/prompts/modes/).
  Each file ships a ``default`` plus a ``models`` map of short per-model
  appendices, added under a ``## Model profile`` heading. Loader:
  `core/modes/prompts.py::resolve_prompt(mode, model)`.
* **MCP server registry** —
  [`registry/mcp.toml`](../registry/mcp.toml) (was inside ``config/tools.toml``).
* **Default permission policy** —
  [`registry/permissions.toml`](../registry/permissions.toml): approvals for
  writes and bash, the `[network]` policy for the web tools
  (`always` | `ask` | `never`, `allow_domains`, SSRF guard in
  `tools/netguard.py`) and the `[sandbox]` for agent bash (macOS
  `sandbox-exec`, writes only in the workspace, temp dirs and package
  caches; `tools/sandbox.py`). Remembered approvals are per exact command or
  user-approved pattern (`core/command_policy.py`).

## Components

`runtime`
: External local model server. First targets are Ollama, llama.cpp server, and MLX-based wrappers if they expose an OpenAI-compatible API.

`agent-core`
: Python orchestration layer: prompts, model routing, tool loop, permissions, session state, and audit log.

`tool-registry`
: A unified registry for internal tools and MCP-imported tools. The agent loop talks to one interface regardless of whether a tool is native Python or MCP.

`mcp-client`
: MCP integration layer. It imports MCP server tools/resources as normal tool specs with JSON schemas, permission tags, and audit logging.

`code-agent`
: Repository assistant (agent mode): read, search, edit and write files; bash for builds, tests and git; web and paper search; repo Q&A.

`chat-agent`
: General assistant: local chat, memory, model profiles, optional RAG over selected local documents.

## Model Profiles

Initial candidates:

- Coding: `Qwen3-Coder-30B-A3B-Instruct` in 4-bit if it fits and is fast enough.
- Fast coding fallback: `Qwen3-Coder-8B` or similar 7B-9B coder model.
- General chat: `Qwen3/Qwen3.5 14B-27B` or `Gemma 3 27B` in 4-bit.
- Reasoning profile: `DeepSeek-R1-Distill-Qwen-14B/32B` or similar distillation.

Large open-weight leaders such as Qwen3-Coder-Next 80B-A3B, Qwen3-Coder 480B-A35B, DeepSeek-V3.2, GLM-4.7, and Kimi K2.x are useful benchmark references, but not local MVP targets on 36 GB unified memory.

## MCP Position

MCP should be a first-class integration layer, not the only tool mechanism.

Use MCP for:

- Filesystem and project servers.
- Browser automation.
- GitHub/GitLab.
- Databases and internal services.
- Future custom project tools shared with other clients.

Use native tools for:

- Extremely local, latency-sensitive code operations.
- Tools that need strict sandboxing.
- Operations where Rust/Python implementation is simpler than running a separate MCP server.

The stable internal abstraction is `ToolSpec`; MCP tools are adapted into that abstraction.

## Typed streaming and chat metadata

- NDJSON events are modeled in Python by [`src/codeagents/core/stream_events.py`](../src/codeagents/core/stream_events.py) (`AgentStreamEvent` union). The HTTP layer serializes with `stream_event_to_json` before writing each line.
- [`ChatMeta`](../src/codeagents/core/schemas.py) describes structured `Chat.meta` fields (`mode`: `agent` | `plan` | `ask` | `research`, LSP folders, terminal session stubs). Merging uses `merge_chat_meta`.
- Session `mode` picks the tools the model sees: a per-mode whitelist plus a permission filter, both in [`core/modes/__init__.py`](../src/codeagents/core/modes/__init__.py).

## MCP client and CodeAgents MCP server

- [`src/codeagents/surfaces/mcp/bridge.py`](../src/codeagents/surfaces/mcp/bridge.py) discovers enabled servers from `[mcp.*]` in `registry/mcp.toml`, runs `tools/list` over stdio, and registers each remote tool as `mcp.<server>.<tool>` with `mcp_input_schema` for OpenAI-style payloads. Set `CODEAGENTS_DISABLE_MCP=1` to skip.
- [`src/codeagents/surfaces/mcp/server.py`](../src/codeagents/surfaces/mcp/server.py) exposes native workspace tools to external MCP clients (`codeagents-mcp` entry point). Workspace root: env `CODEAGENTS_WORKSPACE`.

## LSP (optional)

- [`registry/lsp.toml`](../registry/lsp.toml): one `[servers.<name>]` table per language server (`command`, `args`, `languages`, `root_markers`, `idle_timeout_seconds`). `enabled = "auto"` (the default for pyright, rust-analyzer, typescript-language-server and gopls) turns a server on when its `command` is on `PATH`; `CODEAGENTS_LSP_AUTO=0` switches auto entries off. With an enabled server the agent gets `lsp_definition`, `lsp_references`, `lsp_hover`, `lsp_workspace_symbol`, `lsp_diagnostics` and `code_context`, and `write_file` / `edit_file` results carry `diagnostics`. Implementation: [`src/codeagents/lsp/`](../src/codeagents/lsp/).

## HTTP: attachments

- `POST /chat/upload` — JSON `{ "filename", "content_base64", "subdir"?: "uploads", "chat_id"? }` writes under `<workspace>/.codeagents/<subdir>/`; with `chat_id` the workspace is that chat's (the one its runs use: chat meta, else its project root), otherwise the server's pinned workspace.

## Web GUI (browser)

- SPA in [`gui/`](../gui/): same HTTP + NDJSON contract as the Rust TUI. Served in production at **`/ui/`** when `codeagents serve --gui-dir …` is used (bundled inside **`CodeAgents.app`**). Architecture and CORS: [`docs/gui-architecture.md`](gui-architecture.md). Optional env: `CODEAGENTS_CORS_ORIGINS` (comma-separated); empty disables CORS reflection. Launcher: [`docs/services_manager.md`](services_manager.md).
