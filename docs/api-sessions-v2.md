# Sessions API v2 — projects, server-owned runs, inter-session messaging

Shared contract for the backend (`src/codeagents/surfaces/http/`), the desktop
GUI (`gui/`) and the VS Code / Cursor extension (`extensions/codeagents-vscode/`).
All three are implemented against this document; change it first if the
contract has to move.

Base URL: `http://127.0.0.1:8765` (configurable). All bodies are JSON
(`Content-Type: application/json`). Streams are NDJSON (one JSON object per
line, `Content-Type: application/x-ndjson`).

## Concepts

- **Project** — a named working directory (`root`). Every chat belongs to a
  project; all chats of a project share the same workspace root, so several
  agents can work on different tasks in one codebase.
- **Session** — a chat. Each session has its own agent (own cwd, own history)
  and at most one active **run** at a time. Runs execute on the server and
  survive client disconnects; any number of windows can watch the same
  session.
- **Inbox** — messages one session sends to another.

## Data shapes

```ts
type Project = {
  id: string;            // stable id, url-safe
  name: string;          // defaults to basename(root)
  root: string;          // absolute path
  created_at: string;    // ISO 8601
  updated_at: string;
};

type SessionStatus = "idle" | "running" | "awaiting_approval" | "error";

type ChatSummary = {
  id: string;
  project_id: string | null;
  title: string;
  updated_at: string;
  status: SessionStatus;
  mode: "agent" | "plan" | "ask" | "research";
  last_model: string | null;
  inbox_unread: number;
};
```

Chats keep their existing on-disk format (`Chat` in `core/schemas.py`); the
project link lives in `chat.meta.project_id` and `chat.meta.workspace`
(= project root). `chat.meta.cwd` is the agent's current directory.

## Projects

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/projects` | — | `{projects: Project[]}` newest first. If none exist, a project for the server's pinned workspace is created on the fly. |
| POST | `/projects` | `{root: string, name?: string}` | `Project`. Idempotent per resolved `root` (returns the existing project). `~` is expanded; a missing directory is created if its parent exists. |
| PATCH | `/projects/{id}` | `{name?: string}` | `Project` |
| DELETE | `/projects/{id}` | — | `{deleted: true}`. Chats are kept; their `project_id` becomes `null`. |
| GET | `/projects/{id}/chats` | — | `{chats: ChatSummary[]}` newest first |
| POST | `/projects/{id}/chats` | `{title?: string, mode?: string, model?: string}` | `ChatSummary` (empty chat) |

Chats without a project are listed by `GET /chats?project_id=none` (existing
`GET /chats` keeps working and gains `project_id` + `status` per item).

## Runs (server-owned history)

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/chats/{id}/messages` | `{text: string, mode?: string, model?: string}` | `202 {run_id, chat_id}`; `409 {error: "busy"}` if a run is active |
| GET | `/chats/{id}/events?after=<seq>` | — | NDJSON stream (below) |
| POST | `/chats/{id}/cancel` | — | `{cancelled: boolean}` |
| POST | `/chat/confirm` | `{decision_id, approved, remember?}` | existing endpoint, unchanged |

`POST /chats/{id}/messages` appends the user message to the stored chat on the
server, then starts a run. The client never sends history. `mode` / `model`
default to the chat's last ones (`meta.mode`, `meta.last_model`) and are
saved back to `meta`.

### Event stream

`GET /chats/{id}/events?after=N` first replays buffered events of the current
(or most recent) run with `seq > N`, then streams live events until the run
ends. Every line is one of the existing stream events
(`core/stream_events.py`: `delta`, `thinking`, `tool_call`, `tool_call_start`,
`tool_call_delta`, `tool_result`, `tool_pending`, `notice`, `error`,
`context_usage`, `model_info`, `done`, …) plus two fields:

```json
{"seq": 17, "run_id": "r_…", "type": "delta", "content": "…"}
```

Extra event types:

- `{"type": "run_start", "run_id", "seq", "user_text", "mode", "model"}` — first event of every run.
- `{"type": "run_end", "run_id", "seq", "status": "completed" | "cancelled" | "error"}` — last event; the stream closes after it.
- `{"type": "idle", "seq"}` — sent instead of a replay when nothing is running and there is nothing after `seq`; the stream closes.

Clients render a run by applying events in `seq` order and reconnect with
`after=<last seen seq>`. After `run_end` they reload `GET /chats/{id}` for the
persisted history. `tool_pending` events carry `decision_id`; any window may
answer through `/chat/confirm`.

### Global status stream

`GET /sessions/stream` — NDJSON for sidebars:

```json
{"type": "session_status", "chat_id": "…", "project_id": "…", "status": "running"}
{"type": "inbox", "chat_id": "<target>", "from_chat_id": "…", "preview": "…"}
{"type": "chat_updated", "chat_id": "…", "project_id": "…", "title": "…"}
{"type": "ping"}
```

A `ping` is sent every 15 s.

## Inter-session tools (agent-facing)

Native tools available to the model in all modes. They only see sessions of
the **same project**.

- `list_sessions()` → `[{chat_id, title, status, mode, last_message_preview}]`
- `read_session(chat_id, last_n = 6)` → the last messages of another session
  (text only, each truncated).
- `send_to_session(chat_id, message, start = false)` → puts the message into
  the target's inbox. With `start: true` and the target idle, the server
  immediately starts a run in the target with that message. Otherwise it is
  delivered at the start of the target's next run as a user message
  `"[Message from session «<title>» (<chat_id>)]\n<message>"`.

## Embedding (VS Code / Cursor)

The GUI supports `/ui/?embed=vscode&project=<id>&chat=<id>`: no project
sidebar, the given chat open. Inside an iframe the GUI talks to its host with
`window.parent.postMessage`:

- GUI → host: `{type: "openFile", path, line?}`, `{type: "ready"}`.
- Host → GUI: `{type: "insertText", text}` (append to the composer).
