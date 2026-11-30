# Sessions API v2 — projects, server-owned runs, inter-session messaging

Shared contract for the backend (`src/codeagents/surfaces/http/`), the desktop
GUI (`gui/`) and the VS Code / Cursor extension (`extensions/codeagents-vscode/`).
All three are implemented against this document; change it first if the
contract has to move.

Base URL: `http://127.0.0.1:8765` (configurable). All bodies are JSON
(`Content-Type: application/json`). Streams are NDJSON (one JSON object per
line, `Content-Type: application/x-ndjson`).

Authentication: every endpoint except `GET /health`, the static `/ui/`
shell and `GET /preview/<token>/…` (its URL token, minted by the
token-checked `GET /chats/{id}/preview`, is its own credential) needs the API
token, sent as `Authorization: Bearer <token>` (or
`X-CodeAgents-Token`; `?token=` is accepted on GET for media URLs). The
server creates it once in `~/.codeagents/api_token` (mode 0600;
`CODEAGENTS_API_TOKEN_FILE` moves it, `CODEAGENTS_API_TOKEN` sets it,
`CODEAGENTS_API_TOKEN_DISABLED=1` turns the check off). The `/ui/` shell
served to a client on the same machine carries the token in
`<meta name="codeagents-api-token">` and an HttpOnly cookie, so the GUI needs
no setup. Missing or wrong token: `401 {"error": "unauthorized"}`.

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
  mode: "ask" | "agent" | "plan";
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
| PATCH | `/chats/{id}/runs/{run_id}/permissions` | `{permission_level: "minimal" \| "default" \| "full_access"}` | Change the active Agent run. Emits `permissions_changed`. Full access rechecks a waiting call. Stale run IDs return 409. |
| POST | `/projects` | `{root: string, name?: string}`, `{name: string}`, or `{new_workspace: true, name?: string}` | A name alone creates a transliterated lowercase folder in `~/Documents/CodeAgents/` with a numeric suffix on collision. A supplied root reuses its project. Each standalone allocation creates a unique directory under `~/Documents/CodeAgents/` and returns its project. |
| PATCH | `/projects/{id}` | `{name?: string}` | `Project` |
| DELETE | `/projects/{id}` | — | `{deleted: true}`. Chats are kept; their `project_id` becomes `null`. |
| GET | `/projects/{id}/chats` | — | `{chats: ChatSummary[]}` newest first |
| POST | `/projects/{id}/chats` | `{title?: string, mode?: string, model?: string, reasoning_effort?: string}` | `ChatSummary` (empty chat) |

The sidebar fetches all projects’ `ChatSummary` rows in file-modification order with `GET /chats?view=summary`. The response is `{"chats": [...]}`.
Chats without a project are listed by `GET /chats?project_id=none` (existing
`GET /chats` keeps working and gains `project_id` + `status` per item).

## Runs (server-owned history)

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/chats/{id}/messages` | `{text?: string, attachments?: string[], mode?: string, model?: string, when_busy?: "reject" \| "parallel" \| "after" \| "after_step" \| "interrupt", expected_run_id?: string}` — `text` and/or `attachments` (ids from `POST /chats/{id}/attachments`, see *Attachments and audio*) | `202 {run_id, chat_id, queued?: true}`. Default busy policy returns `409 {error: "busy"}` |
| GET | `/chats/{id}/events?after=<seq>` | — | NDJSON stream (below) |
| POST | `/chats/{id}/cancel` | optional `{run_id: string}` | `{cancelled: boolean}` |
| POST | `/chat/confirm` | `{decision_id, approved, remember?}` | `{delivered: boolean}` (`false`: already answered, e.g. from another window); `410` once the prompt is closed, `404` for an unknown id (see *Errors*) |
| PATCH | `/chats/{id}/messages/{index}` | `{transcript: string, attachment_id?: string}` | `{message}` — corrects a voice message's transcript (below); `409 {error: "busy"}` while a run is active |
| POST | `/chats/{id}/messages/{index}/rerun` | `{mode?: string, model?: string}` | `202 {run_id, chat_id}` — runs user message `index` again (below); `409 {error: "busy"}` |

`POST /chats/{id}/messages` appends the user message to the stored chat on the
server, then starts a run. The client never sends history. `mode` / `model`
default to the chat's last ones (`meta.mode`, `meta.last_model`) and are
saved back to `meta`.

Historical mode names are accepted on writes and normalized on reads. `quick` and
`research` resolve to `ask`. `maintain` and `general` resolve to `agent`. Other
mode names on writes return HTTP 400. Model profile keys are independent of the mode.

### Reasoning effort

`GET /models/reasoning?model=<profile key or model name>` returns
`{key, levels, default}`, where `key` identifies the resolved model profile
and `default` is the effective profile or runtime default when known. An empty
`levels` array means the client has no reasoning control to show. Ollama's
`/api/show` provides the model's available values, including whether it can be
turned off. Profiles and provider quirks can also declare `reasoning_values`.

`PATCH /chats/{id}/reasoning` accepts `{model, reasoning_effort}`. Use a
returned level (`none` means Off and `on` means On) or `null` to restore the
default. The response gives `{key, reasoning_effort}` and the saved choice is
available in `chat.meta.reasoning_effort[key]`. The preference applies when a
run starts with that profile. Queued runs read the current preference when they
start. Auto routing and fallback models use their own defaults.

### Activation capture

`GET /chats/{id}/activation-capture?model=<profile key or model name>` reads
the preference and capability of the selected source. Without `model`, the
API uses the chat's model or task. With Auto, capability is unresolved.

`PATCH` on the same URL accepts `{"enabled": true, "layer": 12}`. Supply
either field or both. `enabled` defaults to `false` in new and existing chats
without a saved preference. `layer` is a zero-based integer. Pass `null` to
restore the profile's `quirks.layer` (zero if unset). HTTP 400 rejects invalid
values and layers outside the known decoder range. The worker checks that
range again using the loaded model's metadata, excluding any MTP tail.

Both routes return `enabled` (the saved preference), `supported` (source
capability), `effective` (capture planned for the next request), `model`,
`provider_kind`, `layer` (the saved override or null), `effective_layer`
(the resolved layer when valid), `default_layer`, `layer_count` (null when
unknown) and `gguf_profiles`. `reason_code` and `reason` are null when the
source and layer are usable. The codes are `model_not_selected`,
`runtime_unsupported`, `profiling_dependency_unavailable`,
`gguf_unavailable`, `profiling_config_invalid` and `layer_out_of_range`.

`applies_to` is always `"next_model_request"`. An already dispatched
request retains its capture setting and layer. The next request can occur
within the same run, for example after a tool result. Turning capture off
skips the GGUF tensor callback and row statistics. Turning it on preserves
the existing sampling cadence and uses the chosen layer for focused samples.

Offer **Выбрать GGUF-профиль** for an unsupported source when
`gguf_profiles` is nonempty. Each option has `key`, `name`, `provider_kind`,
`device`, `source_model` (the configured Ollama tag or null),
and `matches_source_model`. A match means the GGUF comes from the selected
local Ollama tag's manifest. That tag can contain variants for other
runners. Highlight matching options first and show **llama.cpp** with the
reported device. `device` is `"metal"`, `"gpu"` (other GPU backend), or
`"cpu"`. It is `"auto"` while the capability probe is pending or unavailable.
A later GET returns the resolved device once available. The probe loads
no weights. Configure `device = "auto"` (default) or
`"cpu"` in `[providers.<id>.quirks]`. For auto, each worker checks
GPU offload support before loading its model, with capture on or off.
Selecting a profile is a separate model choice made
by the user through the normal model picker. These options reuse weights
already on disk.

### Sending during a reply

Without `expected_run_id`, an idle chat starts the message immediately for every `when_busy` value.
For an active chat the server applies the selected policy atomically.

| `when_busy` | Behaviour |
|---|---|
| `reject` (default) | Returns HTTP 409. |
| `parallel` | Starts a child chat in the same project from the live conversation prefix. The response gives the child’s `chat_id`. Its `meta.parent_chat_id` points to the original. Both chats can use their recordings and stop independently. |
| `interrupt` (composer Enter) | Queues the message in the same chat and stops the active generation. After its partial text, reasoning and tool results are saved, the next turn starts. |
| `after_step` | Queues a message in the same FIFO. At the next completed tool batch the current run emits `done.stop_reason="after_step"` and ends normally. All calls and results are saved before the next queued run starts. |
| `after` | Returns HTTP 202 with the original `chat_id`, a distinct `run_id` and `queued: true`. The server validates attachment IDs on submission. It appends the message and starts its run once earlier turns have finished and their history has been saved. |

Optional `expected_run_id` is checked under the admission lock against the active
or preparing run. A different run or an idle chat returns HTTP 409
`{"error":"stale_run"}` without enqueuing or starting a message.

An `after_step` submission leaves generation, tool arguments, approvals and
executing tools alone. A run without another tool batch ends naturally.
A request admitted after the batch check waits for the following boundary.
Cancelling the queued receipt before the check withdraws its handoff request.
Concurrent queued submissions run in the order the server accepts them.
Each keeps its submitted text, recording IDs, mode and model overrides.
For paperclip files the GUI passes a fresh `subdir` to `POST /chat/upload`
for each follow-up upload, so identical filenames keep distinct workspace paths.
A cancelled or failed active run can be followed by queued messages. The
next turn sees the partial answer saved by the previous run. Clients can
follow each turn's ordinary `run_start` through `run_end` using the chat's
event cursor. A failure to prepare an acknowledged turn emits an error
and `run_end` with its reserved ID.

Posting `{run_id}` to `/chats/{id}/cancel` removes that message if it is
waiting or stops that specific run if it has started. A removed message
never enters chat history and emits no run events. An unknown, finished
or other chat's ID returns `{cancelled: false}`. An empty body stops only
the current run. Shutdown discards waiting messages. The queue lives in
process memory and a restarted server starts with an empty queue.

### Run permissions

Message and rerun requests accept `permission_level: "minimal" | "default" | "full_access"`.
Minimal requires a fresh decision for each tool call, including reads and searches.
Default uses the workspace approval policy. Full access automatically applies file
edits and allows terminal and network calls. The Trash tool and recognized destructive
shell commands still require a one-time decision.
An explicit `full_access` applies to that Agent run, including a submitted
follow-up once it starts. The Agent permissions selector also updates the active run by its ID.
`run_start.permission_level` reports the initial grant and `permissions_changed` reports live changes. Ask and Plan runs
always report `default`.

### Correcting a transcript, running a message again

`{index}` is the message's `index` in `GET /chats/{id}`. Unknown index:
`404 {error: "message_not_found"}`; not a user message, no recording, an
empty transcript: `400 {error}`.

- `PATCH /chats/{id}/messages/{index}` replaces the speech-to-text transcript
  of the message's recording (`attachment_id` picks one when there are
  several). The recording stays attached; the audio item gets
  `meta: {transcript_edited: true, transcript_original: "<what STT heard>"}`.
  Models that cannot listen get the corrected text instead of the recording;
  models that listen get it as a text part after the recording. The
  attachment's own metadata gets the transcript too, so attaching it again
  reuses the fix. Nothing is re-run.
- `POST /chats/{id}/messages/{index}/rerun` drops every message after user
  message `index` (their recall chunks too) and starts a run for it without
  appending anything — the "edit and resend" of a voice message, and
  «Повторить» after a stalled run. The run is an ordinary run: `run_start`
  (with the message's text as `user_text` and its recordings, with their
  current transcripts, as `attachments`), events, `run_end`. Unread inbox
  mail waits for the next regular message.

### `meta.last_run`

When a run ends, the chat's meta records how (so a client can show it after
a reload, until the next run ends):

```ts
type LastRun = {
  run_id: string;
  status: "completed" | "cancelled" | "error";      // = run_end.status
  permission_level?: "minimal" | "default" | "full_access"; // effective grant, when recorded
  stop_reason?: string;   // done.stop_reason: completed | stalled | stuck | max_turns | empty_response | error | …
  model?: string;         // the model that answered (model_info)
  ended_at: string;       // ISO 8601, UTC
  usage?: {               // the last context_usage event of the run
    prompt_tokens: number; completion_tokens: number; total_tokens: number;
    context_window: number; tokens_per_second?: number; prompt_tokens_per_second?: number;
    first_token_seconds?: number; // model request to first text, thinking or tool token
  };
};
```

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

- `{"type": "run_start", "run_id", "seq", "user_text", "mode", "model", "permission_level", "attachments"?: Attachment[]}` — first event of every run (`attachments` only when the new user message has some, `user_text` is `""` for a voice-only message).
- `{"type": "run_end", "run_id", "seq", "status": "completed" | "cancelled" | "error"}` — last event; the stream closes after it.
- `{"type": "idle", "seq"}` — sent instead of a replay when nothing is running and there is nothing after `seq`; the stream closes.

Agent stream event `retract` (also on the legacy `POST /chat/stream`):

```json
{"type": "retract", "reason": "stalled", "text": "Hel", "thinking": "Let me", "tool_calls": 0}
```

The stall watchdog cancelled a model request that went silent and is
sending it again; the retry streams its whole reply anew. Discard what the
cancelled request streamed: `text` is exactly its `delta` content and
`thinking` its `thinking` content, so each is a suffix of the reply text /
thinking streamed since the last `tool_result` (it may span several blocks
when thinking and text alternate). `tool_calls` is the number of tool cards
it opened with `tool_call_start` that never got their `tool_call`; drop the
last that many unfinished cards. A request that already completed a tool
call is never retried, so `retract` never removes a `tool_call` or a
`tool_result`. It is followed by a `notice` ("… Retrying once."). The
persisted chat never contains the retracted text.

Clients render a run by applying events in `seq` order and reconnect with
`after=<last seen seq>`. After `run_end` they reload `GET /chats/{id}` for the
persisted history. `tool_pending` events carry `decision_id`; any window may
answer through `/chat/confirm`. A prompt closes when its run is cancelled
or ends while it shows, or after 300 s without an answer (then rejected);
answering it later is a `410` and the tool call stays rejected.

In Agent and Plan, the model can set `ask_user_reason` on a native tool call.
The server sends that reason in `tool_pending.warning`, alongside any policy
warning for the same action. The decision covers only that call
(`remember_supported: false`). A declined request produces a rejected tool
result. Routine calls omit the field and follow the workspace policy.

### Global status stream

`GET /sessions/stream` — NDJSON for sidebars:

```json
{"type": "session_status", "chat_id": "…", "project_id": "…", "status": "running"}
{"type": "inbox", "chat_id": "<target>", "from_chat_id": "…", "preview": "…"}
{"type": "chat_updated", "chat_id": "…", "project_id": "…", "title": "…"}
{"type": "ping"}
```

A `ping` is sent every 15 s.

## Attachments and audio

Voice messages: the client uploads a recording, then sends a message that
refers to it. Models with an audio encoder hear the recording itself;
others get a text placeholder (details, models and limits: `docs/audio.md`).

```ts
type Attachment = {
  attachment_id: string;  // "a_" + 12 hex chars, unique within the chat
  kind: "audio";
  name: string;           // original filename, or "recording.<ext>"
  mime: string;           // e.g. "audio/webm"
  bytes: number;          // size of the upload
  duration_s: number;     // measured after decoding
};
```

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/chats/{id}/attachments` | `{content_base64: string, filename?: string, mime?: string}` | `Attachment` |
| GET | `/chats/{id}/attachments/{attachment_id}` | — | the original upload as bytes (`Content-Type` = its mime; `?format=wav` → the 16 kHz mono WAV models get); honours a single `Range: bytes=a-b` |
| POST | `/audio/transcribe` | `{content_base64: string, filename?: string, mime?: string, model?: string, language?: string}` | `{text, model, duration_s}` |
| GET | `/audio/models` | `?model=<key or name>` (optional) | `{models: [{key, name, provider, can_listen, max_clip_s, source}], transcribe_model: string \| null}` |

- `content_base64` is raw base64 **or a data URL** (`FileReader.readAsDataURL`
  output, e.g. `data:audio/webm;codecs=opus;base64,…`); the mime comes from
  `mime`, else the data URL, else the filename. Any format ffmpeg decodes is
  accepted (webm/opus from Chrome's `MediaRecorder`, mp4/m4a from Safari, wav,
  mp3, ogg, flac, aiff). Limits: 50 MB, 0.5 s – 20 min.
- Errors: `400 {error}` for non-audio types, undecodable/too short/too long
  recordings, unknown attachment ids in `POST /chats/{id}/messages`;
  `404 {error: "chat_not_found"}` / `{error: "attachment_not_found"}`.
- In `GET /chats/{id}` an attached recording is a content item of the user
  message, after its text:
  `{type: "audio", audio: "", path: "<attachment_id>.wav", attachment_id, name, duration_s, mime}`
  (`audio` is legacy inline text — older chats may have only that; `path` is
  relative to the chat's `attachments/` folder). Play it back with
  `GET /chats/{id}/attachments/{attachment_id}`.
- When the run's model cannot listen, the run has a
  `{"type": "notice", "level": "warn", "message": "1 audio attachment sent to '<model>' as a text placeholder: …"}`
  event.
- `POST /audio/transcribe` is for dictation into the composer: it uses
  `model` (must be able to listen: else `400 {error: "model_cannot_listen", message}`)
  or the first model that can, and answers
  `503 {error: "no_audio_model", message}` when there is none. Runtime
  failures are `502 {error}`. `GET /audio/models` tells a client which of
  the two to offer (voice message to an audio model vs. dictation); it asks
  the runtimes (Ollama `/api/show`, llama-server `/props`) but never loads a
  model.

Browser sketch:

```js
const rec = new MediaRecorder(stream, { mimeType: "audio/webm;codecs=opus" });
// … rec.ondataavailable → chunks; rec.stop() …
const blob = new Blob(chunks, { type: rec.mimeType });
const dataUrl = await new Promise((ok) => {
  const reader = new FileReader();
  reader.onload = () => ok(reader.result);
  reader.readAsDataURL(blob);
});
const post = (path, body) =>
  fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then((r) => r.json());
const att = await post(`/chats/${chatId}/attachments`, { content_base64: dataUrl, filename: "voice.webm" });
await post(`/chats/${chatId}/messages`, { text: "", attachments: [att.attachment_id] });
// dictation instead: const { text } = await post("/audio/transcribe", { content_base64: dataUrl });
```

## Inter-session tools (agent-facing)

Native tools available to the model in all modes. They only see sessions of
the **same project**. (Exception: `send_to_session` is a `propose`-level
tool and ask mode only allows reading and web lookup, so in ask mode the model
gets `list_sessions` / `read_session` only — see the backend notes below.)

- `list_sessions()` → `[{chat_id, title, status, mode, last_message_preview}]`
- `read_session(chat_id, last_n = 6)` → the last messages of another session
  (text only, each truncated).
- `send_to_session(chat_id, message, start = false)` → puts the message into
  the target's inbox. With `start: true` and the target idle, the server
  immediately starts a run in the target with that message. Otherwise it is
  delivered at the start of the target's next run as a user message
  `"[Message from session «<title>» (<chat_id>)]\n<message>"`.
  A session never starts a run in a session whose mode allows more than its
  own (e.g. a restricted session → agent): the message is still queued and the
  result is `{status: "queued", started: false, note: "…cannot start a run
  in a more privileged session…"}`.

## Embedding (VS Code / Cursor)

The GUI supports `/ui/?embed=vscode&project=<id>&chat=<id>`: no project
sidebar, the given chat open. Inside an iframe the GUI talks to its host with
`window.parent.postMessage`:

- GUI → host: `{type: "openFile", path, line?}`, `{type: "ready"}`.
- Host → GUI: `{type: "insertText", text}` (append to the composer). The GUI
  only accepts host messages in embed mode, from `window.parent`, with a
  `vscode-webview://…` origin (or its own origin).

## Backend implementation notes

How the backend (`surfaces/http/runs.py`, `stores/projects.py`,
`tools/sessions.py`) fills in details the contract above leaves open. All
of it is additive; nothing above changed shape.

### Deviations

- **`send_to_session` is not offered in ask mode.** It is a `propose` tool
  (it can start runs elsewhere) and ask mode permits reading and web lookup. `list_sessions` / `read_session` are in all three modes.
  Agent and Plan also offer `send_to_session`.
- A supplied project root must be absolute after `~` expansion. The standalone GUI allocates its folder when the user sends the first message. The project-level plus uses the existing project.
- In Agent and Plan, `@src/main.py:10-20` includes an editable excerpt in the request. Up to three explicit ranges of at most 80 lines share a 6,000-character source budget.

### Errors

| Status | Body | When |
|---|---|---|
| 400 | `{error: "<message>"}` | bad body/query; chat id not matching `^[A-Za-z0-9_-]{1,64}$` (percent-decoded first — this also closes path traversal) |
| 404 | `{error: "chat_not_found"}` / `{error: "project_not_found"}` | unknown id |
| 404 | `{error: "decision_not_found", message}` | `POST /chat/confirm` for an id this server never issued (or issued before a restart) |
| 409 | `{error: "busy"}` | run already active (also returned by the legacy `POST /chat/stream` for a chat with an active v2 run) |
| 410 | `{error: "decision_closed", status: "cancelled" \| "expired", message}` | `POST /chat/confirm` for a prompt whose run was cancelled or closed, or that expired unanswered |

### Runs and the event stream

- `seq` is per chat and restarts at 0 when the server restarts. A cursor
  greater than the server's latest `seq` is treated as stale: a running
  chat replays its current run from `run_start`, an idle one answers
  `idle`.
- If `after` points inside the *previous* run (the client missed its end),
  the stream replays that run's tail and closes after its `run_end`;
  reconnect with the new cursor to get the next run. `after=0` (or a cursor
  before the buffer) always means "the current or most recent run".
- Buffer: the current and the previous run, at most 20 000 events per chat
  (oldest dropped first; `run_start` is always kept, so a replay may have a
  gap after it — the persisted chat is complete). Only the 32 most recently
  finished idle chats keep a buffer; older ones answer `idle`.
- `run_start` may carry `inbox: [{from_chat_id, from_title, text}]` when
  unread inbox messages were delivered at the start of this run. They are
  stored as user messages *before* the new user message, each with
  `content[0].meta.inbox = {from_chat_id, from_title, ts}` so a UI can style
  them. A run started by `send_to_session(start=true)` has no user message
  of its own; its `user_text` is the formatted inbox message.
- `run_end.status` is `error` when the agent loop raised or ended with
  `done.stop_reason == "error"`; the session stays `error` until its next
  run starts. `awaiting_approval` lasts from a `tool_pending` event to the
  next event.
- Cancel is honoured at the run's next event (the agent generator is then
  closed). A pending tool approval is rejected immediately; a long tool
  call (e.g. `bash`) finishes first. An active run emits `run_end` after it stops.
- The chat is persisted during the run (after tool calls/results, notices,
  errors and at least every 1.5 s while tokens stream) and once more just
  before `run_end`, so reloading `GET /chats/{id}` after `run_end` is
  always complete. Meta edits made mid-run (rename, inbox) are kept.
- NDJSON streams are delimited by connection close (`Connection: close`).

### Status stream

- On connect, `/sessions/stream` first sends one `session_status` per
  session that is not `idle`.
- `chat_updated` is sent on chat creation, rename / meta patch, title
  generation, run start (user message appended) and run end. `inbox`
  previews are at most 160 characters.

### Inter-session tools

- Scope: the caller's `meta.project_id`; a chat without a project sees the
  other project-less chats whose `meta.workspace` is the same directory.
  The caller itself is not listed; chats of other projects look missing.
- Results (tools return objects; errors are `{error, message_to_model}`):
  - `list_sessions` → `{current_chat_id, project_id, sessions: [{chat_id, title, status, mode, last_message_preview}]}`
    (newest first, at most 50).
  - `read_session` → `{chat_id, title, status, total_messages, messages: [{role, text}]}`;
    `last_n` is clamped to 1…30, each text to 1 500 characters; assistant
    turns that only called tools read `"[called tools: a, b]"`.
  - `send_to_session` → `{chat_id, status: "queued" | "started", started, run_id?, note?}`.
    A busy target keeps the message queued (`note` says so). Without a
    running server, `start: true` returns `{error: "no_server"}` and queues
    nothing. Messages are capped at 8 000 characters.
- The inbox lives in the target chat's `meta.inbox` as
  `[{from_chat_id, from_title, text, ts, read}]`; read items are pruned to
  the last 20. `ChatSummary.inbox_unread` counts the unread ones.
