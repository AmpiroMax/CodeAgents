# CodeAgents for VS Code and Cursor

Use CodeAgents agents inside the editor, the way Claude Code works:

- A **CodeAgents** activity-bar view lists the **sessions** of the current
  workspace, with live status: running, waiting for approval, unread inbox, error.
- Every session opens in its **own editor panel**. You can put several side by
  side, move one into a separate window, or open the same session in two VS Code
  windows. Runs execute on the server, so closing a panel doesn't stop the agent.
- **Sessions can talk to each other.** Agents in the same project have the
  `list_sessions`, `read_session` and `send_to_session` tools. You can also
  forward text between sessions yourself.
- Editor integration: send the selection to a session, ask about a file, and
  click file links in the chat to jump to the right line.
- **Code actions** on a selection: *Explain*, *Fix* and *Write tests*.
- **Inline completions** (ghost text) from a small local fill-in-the-middle
  model, served by Ollama directly.

The extension is a thin client for the CodeAgents backend
(`codeagents serve`). It follows the contract in
[`docs/api-sessions-v2.md`](../../docs/api-sessions-v2.md). The chat UI is the
CodeAgents web GUI in embed mode (`/ui/?embed=vscode&project=…&chat=…`).

## Requirements

- VS Code **1.85+**, or Cursor (any current version).
- A CodeAgents checkout with its virtualenv (`scripts/install.sh`).
- The web GUI built into `gui/dist`. Session panels load it from the backend:

  ```bash
  cd gui && npm install && npm run build
  ```

## Install

Build the `.vsix`:

```bash
cd extensions/codeagents-vscode
npm install
npm run compile
npx @vscode/vsce package --skip-license   # → codeagents-vscode-0.1.0.vsix
```

Install it in VS Code or Cursor:

```bash
code   --install-extension codeagents-vscode-0.1.0.vsix
cursor --install-extension codeagents-vscode-0.1.0.vsix
```

Or use the UI: open the Extensions view, then **… → Install from VSIX…**.
For development, run without installing:
`code --extensionDevelopmentPath="$PWD"`.

## Point it at the backend

The extension expects the backend at `codeagents.serverUrl` (default
`http://127.0.0.1:8765`). The status bar shows **CodeAgents ●**: green when the
backend is reachable, red when it isn't. Click it for quick actions.

You can start the backend in either of two ways:

1. **From the editor.** Run **CodeAgents: Start Backend**. The first time, the
   extension asks where CodeAgents lives: a repository folder, the
   `codeagents` executable, or a custom command. Your answer is saved in your
   user settings. It then runs this command detached:

   ```
   <repo>/.venv/bin/codeagents serve --host 127.0.0.1 --port 8765 \
       --workspace <workspace folder> --gui-dir <repo>/gui/dist
   ```

   The command runs with cwd set to the workspace folder. Its output goes to
   the **CodeAgents Backend** output channel and is also written to a log file
   in the extension's storage. The backend keeps running when the window
   closes, because other windows may be using it. **CodeAgents: Stop Backend**
   stops it, but only if this extension started it.
2. **Yourself.** Start it from a terminal, `ca-services start`, or
   `CodeAgents.app`. The extension detects it within a few seconds.

| Setting | Default | Meaning |
|---|---|---|
| `codeagents.serverUrl` | `http://127.0.0.1:8765` | Backend base URL. |
| `codeagents.repoPath` | *(empty: asked once)* | CodeAgents clone, used to build the default start command. |
| `codeagents.backendCommand` | *(empty)* | Full shell command that overrides the default. Variables: `${host}`, `${port}`, `${workspaceFolder}`, `${repoPath}`. |
| `codeagents.autoStartBackend` | `false` | Start the backend on activation if it isn't reachable. |
| `codeagents.notifyOnApproval` | `true` | Notify you when a session that isn't on screen waits for a tool approval. |

`repoPath` and `backendCommand` are machine-scoped, so a workspace's
`.vscode/settings.json` can't set them. Starting the backend is also disabled
in untrusted workspaces.

**API token.** The backend wants a token on every endpoint except `/health`
and `/ui/`. The extension reads it from `~/.codeagents/api_token` (written by
the backend on first start) or from `CODEAGENTS_API_TOKEN` /
`CODEAGENTS_API_TOKEN_FILE` in VS Code's environment; the embedded GUI gets it
from the backend itself. A backend on another machine needs the same token in
one of those places.

**Proxies.** Requests to `127.0.0.1` or `localhost` go direct; VS Code doesn't
proxy loopback. When the extension starts the backend itself, it adds
loopback hosts to the backend's `NO_PROXY`.

## Using it

**Sessions view.** In a single-folder workspace the view lists that folder's
sessions directly. A multi-root workspace gets one group per folder. With no
folder open, the view lists every project. Each folder is registered with the
backend through `POST /projects {root}`, which is idempotent.

| Icon | Meaning |
|---|---|
| spinning arrows | a run is in progress |
| bell (yellow) | waiting for a tool approval: open the session to approve |
| envelope (blue) | other sessions sent it messages (the count also appears in the description) |
| error (red) | the last run failed |

Each item's description shows `mode · last model`. The activity-bar badge counts
unread inbox messages plus pending approvals.

Click a session to open it. Hover or right-click for more actions:
**Open to the Side**, **Open in New Window**, **Send Message to Session…**,
**Stop Run**, **Rename…** and **Delete…**. Delete asks for confirmation first.

| Command | Where |
|---|---|
| CodeAgents: New Session… | view title `+`, palette. Choose the mode (agent / plan / ask / research) and an optional title |
| CodeAgents: Open Session… / Open Session to the Side | palette, tree |
| CodeAgents: Send Selection to Session… | editor context menu, **⌘⌥J** / **Ctrl+Alt+J** |
| CodeAgents: Add Selection to Session Composer… | editor context menu. Puts the selection in the composer without sending it |
| CodeAgents: Explain Selection / Fix Selection / Write Tests for Selection | lightbulb (**⌘.** / **Ctrl+.**), editor context menu, palette. See [Code actions](#code-actions) |
| CodeAgents: Toggle Inline Completions | palette. See [Inline completions](#inline-completions) |
| CodeAgents: Ask About This File… | editor and explorer context menus |
| CodeAgents: Send Message to Session… | palette, tree. Type a message, forward another session's last reply, or send the clipboard |
| CodeAgents: Start Backend / Stop Backend / Configure Backend… / Show Backend Log | palette, status bar |
| CodeAgents: Open CodeAgents App in Browser | opens `<serverUrl>/ui/` |

**Send Selection** posts a message like this, then focuses the session's panel:

````
From src/api/routes.py:40-58:
```python
…selected code…
```

<your optional question>
````

If the session is busy (HTTP 409), you can add the text to its composer
instead.

### Code actions

Select some code and open the lightbulb (**⌘.** / **Ctrl+.**) or the editor
context menu:

| Action | Session mode | Message |
|---|---|---|
| **CodeAgents: Explain** | `ask` | Explain what the code does, step by step, with edge cases and possible bugs |
| **CodeAgents: Fix** | `agent` | Find and fix the bug(s), edit the file in place, check the fix. Lists the errors and warnings VS Code reports inside the selection |
| **CodeAgents: Write tests** | `agent` | Write unit tests with the project's existing test framework, where the project keeps its tests, and run them |

The picker lists only sessions in the right mode, the last focused one
first, plus **New ask/agent session…**, which creates a session in that mode
without further questions. When there's no such session yet, one is
created right away. Each message has the instruction, the project-relative
path and line range, the language id and the code in a fenced block. If the
file has unsaved changes, the message says so, because the agent reads the
file from disk. The session panel opens after sending, as with **Send
Selection**.

### Inline completions

The extension shows ghost-text completions as you type. They come from a
small base coder model that fills in the middle: it gets the text before
*and* after the cursor. The extension calls Ollama's `POST /api/generate`
directly, with `prompt` set to the text before the cursor and `suffix` set to
the text after it. It doesn't go through the CodeAgents backend, so
completions work even when the backend is stopped. Install the default
model once:

```bash
ollama pull qwen2.5-coder:1.5b-base
```

| Setting | Default | Meaning |
|---|---|---|
| `codeagents.completion.enabled` | `true` | Turn completions on or off. **CodeAgents: Toggle Inline Completions** flips it |
| `codeagents.completion.model` | `qwen2.5-coder:1.5b-base` | Ollama model. It must support fill-in-the-middle: use a *base* coder model, not an instruct or chat one |
| `codeagents.completion.ollamaUrl` | `http://127.0.0.1:11434` | Ollama server (machine-scoped) |
| `codeagents.completion.maxTokens` | `128` | Output cap per completion (`num_predict`) |
| `codeagents.completion.debounceMs` | `250` | Pause after the last keystroke before asking |
| `codeagents.completion.prefixLines` / `suffixLines` | `300` / `100` | Context lines above and below the cursor, also capped at 12,000 and 4,000 characters |

How it behaves:

- Each keystroke cancels the pending request and aborts the HTTP call in
  flight. A newer request always replaces an older one.
- With code after the cursor on the same line, it completes only that line.
  At the end of a line it can suggest several lines, and it stops at two blank
  lines or where the model starts retyping the code below the cursor.
- It skips files over 1 MB, non-empty selections, the open suggest widget, and
  anything that isn't a `file` or `untitled` document.
- If the model isn't installed, one warning per session offers to run
  `ollama pull` in a terminal. If Ollama isn't running, completions pause
  quietly for 30 seconds before trying again. **Trigger Inline Suggestion**
  (**⌥\\** / **Alt+\\**) retries right away. Failures are logged in the
  **CodeAgents** output channel.
- Requests use `keep_alive: 30m` and a fixed `num_ctx` of 8192, so the model
  stays loaded. The window's first line moves in steps of 32 lines, so
  Ollama can reuse its prompt cache while you type.

**Several windows at once.** Use *Open to the Side* to view sessions next to
each other or next to your code. *Open in New Window*, or right-clicking a tab
and choosing **Move into New Window**, gives a session its own OS window. Open
panels are restored after a reload.

**Sessions talking to each other.** You don't need to set anything up: the
agents use the backend's inter-session tools. When one session messages
another, the target's envelope counter goes up. The message is delivered at
the start of the target's next run, or right away if the sender used
`start: true`.

## How it works

```
VS Code extension ──HTTP/NDJSON──▶ codeagents serve (127.0.0.1:8765)
  ├─ Sessions tree   GET /projects/{id}/chats, POST /projects, GET /sessions/stream
  ├─ Commands        POST /projects/{id}/chats, POST /chats/{id}/messages,
  │                  POST /chats/{id}/cancel, PATCH|DELETE|GET /chats/{id}
  └─ Session panel = WebviewPanel
        └─ <iframe src="<server>/ui/?embed=vscode&project=<pid>&chat=<cid>">
              GUI → host: {type:"ready"}, {type:"openFile", path, line?}
              host → GUI: {type:"insertText", text}

VS Code extension ──HTTP──▶ ollama (127.0.0.1:11434)
  └─ Inline completions  POST /api/generate {model, prompt, suffix} (fill-in-the-middle)
```

- The status stream reconnects with exponential backoff (1 s up to 30 s). A
  watchdog reconnects it after 45 s without data; the server pings every 15 s.
  If the server doesn't implement `/sessions/stream`, the extension polls
  every 10 s instead.
- Health is checked with `GET /health`: every 5–15 s while the backend is down,
  every 30 s while it is up.
- Webview: `enableScripts`, `retainContextWhenHidden`, `portMapping` for the
  backend port, and a CSP whose `frame-src` allows only the backend origin
  (after `asExternalUri`, so remote and Codespaces setups work too). A small
  relay script forwards messages from the iframe to the extension (it checks
  the source window and origin). It queues `insertText` until the GUI reports
  `ready`.
- `openFile`: relative paths resolve against the project root. The extension
  also understands `a.ts:12[:4]`, `a.ts#L12`, `~/…` and `file://…`. Files open
  in an editor group other than the panel's.

## Development

```bash
npm install
npm run compile      # tsc → out/
npm test             # compile + node --test on out/test/*.test.js (loopback only, no VS Code)
```

| File | Role |
|---|---|
| `src/api.ts` | typed API client and normalisers (no `vscode` import) |
| `src/ndjson.ts` | streaming NDJSON reader (handles split lines and split UTF-8) |
| `src/stream.ts` | `/sessions/stream` subscription with backoff and a watchdog |
| `src/paths.ts`, `src/format.ts`, `src/embed.ts`, `src/launch.ts` | pure helpers (unit-tested) |
| `src/completion.ts`, `src/ollama.ts` | completion window, FIM request, output clean-up, back-off; Ollama HTTP client (unit-tested) |
| `src/inline.ts` | inline completion provider and the toggle command |
| `src/selectionActions.ts`, `src/codeActions.ts` | Explain/Fix/Write tests messages (unit-tested) and the code action provider |
| `src/model.ts`, `src/tree.ts` | sessions model and TreeView |
| `src/panels.ts` | session WebviewPanels and their serializer |
| `src/backend.ts`, `src/statusBar.ts` | health, start/stop, status bar |
| `src/commands.ts`, `src/extension.ts` | commands and wiring |

## Known limitations

- VS Code shortcuts such as ⌘P don't work while keyboard focus is inside the
  embedded GUI. Click the editor or press ⌘1 first. This is a limitation of
  nested iframes in webviews.
- The GUI's own `localStorage` inside the panel is separate from the one in
  your browser.
- Inbox counts come from the backend (`inbox_unread`). The extension only
  displays them; it never marks messages as read.
- The status stream has no "session created" or "session deleted" event. Sessions
  created or deleted in another window appear here when this window regains
  focus, after the next status event, or on **Refresh**.
- The extension can't rename projects, or list chats that belong to no project
  (`GET /chats?project_id=none`). Use the full app (`Open CodeAgents App in
  Browser`) for those.

## License

Part of the CodeAgents repository; see the repository root for terms.
