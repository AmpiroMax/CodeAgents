# Web GUI Architecture

## Goals

The GUI is a product UI over the same HTTP/NDJSON contract as the Rust TUI
(`ca`). It must not fork agent behavior: `ca`, the browser UI, and the desktop
launcher all talk to the same `codeagents serve` API.

The current implementation is a Vite + React SPA in [`gui/`](../gui/), served
at `/ui/` by `codeagents serve --gui-dir ...` and bundled into
`CodeAgents.app`.

## Reference Mapping

| Reference | What We Reuse | CodeAgents Implementation |
|-----------|---------------|---------------------------|
| `thirdparty/claude-code-source/ink.ts` | Single render/provider entry point | [`gui/src/components/AppProviders.tsx`](../gui/src/components/AppProviders.tsx) |
| `thirdparty/claude-code-source/components/design-system/ThemeProvider.tsx` | saved theme, preview, `auto` resolution | [`gui/src/design-system/ThemeProvider.tsx`](../gui/src/design-system/ThemeProvider.tsx) |
| `thirdparty/claude-code-source/components/AgentProgressLine.tsx` | compact tool/agent progress line with glyph hierarchy | [`gui/src/components/ChatTimeline.tsx`](../gui/src/components/ChatTimeline.tsx) (`ToolCard`) |
| `thirdparty/claude-code-source/components/BashModeProgress.tsx` | command/progress/output split | tool cards and inline terminal blocks in [`gui/src/components/ChatTimeline.tsx`](../gui/src/components/ChatTimeline.tsx) |
| `thirdparty/claude-code-source/components/FileEditToolDiff.tsx` | framed lazy diff preview | [`gui/src/lib/timeline.ts`](../gui/src/lib/timeline.ts) (`extractDiffSummary`) + timeline diff cards |
| `thirdparty/opencode/packages/app/src/pages/layout.tsx` | sidebar + persisted session layout | [`gui/src/components/Sidebar.tsx`](../gui/src/components/Sidebar.tsx), [`gui/src/hooks/usePersistentState.ts`](../gui/src/hooks/usePersistentState.ts) |
| `thirdparty/opencode/packages/app/src/pages/session.tsx` | session timeline + composer | [`gui/src/App.tsx`](../gui/src/App.tsx), [`gui/src/components/Composer.tsx`](../gui/src/components/Composer.tsx) |
| OpenCode `Tab` mode toggle and `Cmd+K` palette | Tab cycles agent/plan/ask, palette as the only chrome | [`gui/src/App.tsx`](../gui/src/App.tsx), [`gui/src/components/CommandPalette.tsx`](../gui/src/components/CommandPalette.tsx) |
| OpenCode bottom status row | model speed and context-window readout | [`gui/src/components/InferencePanel.tsx`](../gui/src/components/InferencePanel.tsx) |
| `thirdparty/opencode/packages/desktop` | future desktop shell direction: main/preload/renderer, packaging | Current: chat-only Swift/WebKit launcher ([`scripts/macos/CodeAgentsApp.swift`](../scripts/macos/CodeAgentsApp.swift)); future: Electron/Tauri-style shell. |

## UI Shape

The UI is intentionally chat-only: no top-level tabs, no `Workspace` field, no
`Task` selector. The only chrome is the sidebar (chat list) and the bottom
composer, with runtime metrics in the optional Inference dock pane.

```mermaid
flowchart TB
  DesktopShell["CodeAgents.app or browser"] --> WebUi["React SPA at /ui/"]
  WebUi --> Providers["AppProviders and ThemeProvider"]
  Providers --> Layout["Sidebar + ChatHeader"]
  Layout --> Timeline["Claude-like timeline"]
  Timeline --> Messages["messages and thinking"]
  Timeline --> ToolCards["tool cards and permission dialog"]
  Timeline --> DiffCards["diff preview cards"]
  Layout --> Composer["composer + MODE badge"]
  Layout --> InferencePanel["model speed + context usage"]
  Layout --> Palette["Cmd+K command palette"]
  WebUi --> Api["CodeAgents HTTP API"]
  Tui["ca TUI"] --> Api
```

### Keyboard Model

| Keys | Action |
|------|--------|
| `Tab` (outside text fields) | cycle mode `agent → plan → ask` |
| `Cmd+K` / `Ctrl+P` | open command palette |
| `Esc` | close palette |
| `↑` / `↓` + `Enter` | navigate / pick palette command |
| `Cmd/Ctrl + Enter` | send message |

### Workspace Defaulting

The composer never asks for a path. The browser sends an empty `workspace` and
[`src/codeagents/surfaces/http/server.py`](../src/codeagents/surfaces/http/server.py)'s `/chat/stream`
handler falls back to `Path.home()`. The agent itself navigates via tools when
the user instructs it where to work.

### Auto-Naming

After the first user message in a fresh chat, the GUI fires
`POST /chats/{id}/title` with that prompt. The server runs a one-shot
inference with a strict 3-5 word system prompt and persists the result via
`ChatStore.update_meta`. The call is fire-and-forget; failures are silent.

## State And Streaming

The GUI keeps saved chat state from `GET /chats/{id}` separate from live stream
state. Saved messages are converted with `wireMessagesToTimeline()`. Streaming
rows from `POST /chat/stream` are folded by `appendStreamRow()` into typed
timeline items:

- `delta` → live assistant block
- `thinking` → thinking block
- `tool_call_start` / `tool_call_delta` / `tool_call` / `tool_result` → one
  `ToolCard`
- `tool_pending` → permission card + dialog using `POST /chat/confirm`
- `terminal_output` → inline terminal block
- `notice`, `model_info`, `done`, `error` → timeline status rows
- `context_usage` (added) → not appended; routed via `contextUsageFromRow()`
  into the Inference pane (`prompt_tokens` / `completion_tokens` /
  `context_window`)

## Audio Input And Model Picker

- Composer mic (`components/VoiceInput.tsx`, `hooks/useVoiceRecorder.ts`): a
  pure state machine (`recorderReducer` in `lib/audio.ts`: idle → requesting
  → recording → processing) drives MediaRecorder. It records webm/opus, or
  mp4/aac in WebKit. **voice** uploads the clip and sends it as a voice
  message. **dictate** inserts the result of `/audio/transcribe`. Details:
  [audio.md](audio.md#gui).
- Recordings in user messages render as `<audio>` players: persisted
  `{type: "audio", attachment_id}` items, and `run_start.attachments` while the
  run is live.
- The header's `ModelPicker` groups models by provider. It merges
  `GET /models`, `GET /providers`, `GET /inference/models` and
  `GET /audio/models` (`lib/models.ts` → `buildModelGroups`). The palette's
  **Providers…** shows `GET /providers?health=1` (read-only).

## Desktop Shell

`CodeAgents.app` currently remains a native Swift/WebKit launcher. It starts
Ollama + `codeagents serve`, bundles `gui/dist`, and opens `/ui/` in a WebKit
tab. This keeps the TUI compatible because the API stays at
`http://127.0.0.1:8765`.

API token: the server hands it to the `/ui/` page (`<meta
name="codeagents-api-token">` + an HttpOnly cookie) and `lib/auth.ts` adds
`Authorization: Bearer` to every API `fetch`, so nothing is needed in the
app. For the Vite dev server set `VITE_CODEAGENTS_API_TOKEN` to the contents
of `~/.codeagents/api_token`; a LAN client can open `/ui/?token=…` once.

OpenCode's desktop package is the model for a future replacement:

- `main` process owns windows, menus, store, and service lifecycle.
- `preload` exposes a minimal bridge.
- `renderer` hosts the web UI.
- packaging is app-first rather than "open browser and run commands".

## Endpoints Used

| Method | Path | Role |
|--------|------|------|
| GET | `/health` | connectivity |
| GET | `/chats` | sidebar list |
| GET | `/chats/{id}` | load transcript |
| POST | `/chats` | create chat (`title`, `meta`) |
| PATCH | `/chats/{id}` | rename / merge meta without rewriting messages |
| DELETE | `/chats/{id}` | remove chat from disk |
| POST | `/chats/{id}/title` | model-generated 3-5 word title (auto-naming) |
| POST | `/chat/stream` | NDJSON agent turn (`chat`, `task`, `workspace`, optional `mode`) — empty `workspace` defaults to `$HOME` |
| POST | `/chat/upload` | base64 file → `<project root>/.codeagents/uploads/`; sent with `chat_id` once the chat exists, so the file lands in the chat's project (not the server's pinned workspace) |
| POST | `/chat/confirm` | approve/deny pending tool (`decision_id`) |
| POST | `/chats/{id}/attachments` | upload a recording (voice message / audio file) |
| GET | `/chats/{id}/attachments/{aid}` | play it back (`?format=wav` fallback) |
| POST | `/audio/transcribe` | dictation |
| GET | `/audio/models` | who can listen (mic default, mic glyph in the picker) |
| GET | `/models`, `/providers` | model picker grouped by provider; palette **Providers…** (`?health=1`) |
| GET/POST/PATCH/DELETE | `/jobs`, `/jobs/{name}[/run\|/stop\|/log]`, `/jobs/scheduler` | «Фоновые задачи» › «По расписанию» (`components/BackgroundTasks.tsx`, `lib/backgroundApi.ts`); see [runtime.md](runtime.md#scheduled-jobs-and-background-processes) |
| GET/POST | `/processes`, `/processes/{id}/log`, `/processes/{id}/kill` | «Фоновые задачи» › «Процессы агентов»; header pill `BackgroundIndicator` counts running jobs + processes |

## Tests

- Python: [`tests/test_server_cors.py`](../tests/test_server_cors.py),
  [`tests/test_server_gui_static.py`](../tests/test_server_gui_static.py),
  [`tests/test_server_chats_crud.py`](../tests/test_server_chats_crud.py),
  [`tests/test_stream_context_usage.py`](../tests/test_stream_context_usage.py)
- TypeScript: [`gui/src/lib/ndjson.test.ts`](../gui/src/lib/ndjson.test.ts),
  [`gui/src/lib/api.test.ts`](../gui/src/lib/api.test.ts),
  [`gui/src/lib/timeline.test.ts`](../gui/src/lib/timeline.test.ts),
  [`gui/src/components/CommandPalette.test.ts`](../gui/src/components/CommandPalette.test.ts)
