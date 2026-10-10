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
npm test             # compile + node --test on out/test/*.test.js (no network, no VS Code)
```

| File | Role |
|---|---|
| `src/api.ts` | typed API client and normalisers (no `vscode` import) |
| `src/ndjson.ts` | streaming NDJSON reader (handles split lines and split UTF-8) |
| `src/stream.ts` | `/sessions/stream` subscription with backoff and a watchdog |
| `src/paths.ts`, `src/format.ts`, `src/embed.ts`, `src/launch.ts` | pure helpers (unit-tested) |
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
