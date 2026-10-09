# Launcher and `ca-services`

## macOS app: `CodeAgents.app`

Primary way to run the stack without the terminal:

```bash
scripts/install_app.sh
```

This builds **`/Applications/CodeAgents.app`** (override with `CODEAGENTS_APP_INSTALL_DIR`), bundles:

- `ca-services` (Rust) in `Contents/Resources/`
- built web UI (`gui/dist`) in `Contents/Resources/gui/`
- native shell (`CodeAgents`) with **WebKit** for the chat tab

Behavior:

- On launch, **starts Ollama** (if not listening on `:11434`) and **`codeagents serve`** on `:8765` with:
  - `--workspace` = `~/Documents` by default, or the folder chosen via **«Папка workspace…»** (also written to `~/.codeagents/launcher.toml` for CLI defaults).
  - `--gui-dir` = bundled `Resources/gui` so the API serves **`http://127.0.0.1:8765/ui/`**.
- **Чат** tab loads that URL inside the app (no need to run `npm run dev` for daily use).
- Quitting the app runs **`ca-services stop`**, which stops only the processes ca-services itself started (see below).
- Child processes get the app's own environment (`OLLAMA_MODELS`, `OLLAMA_HOST`, `CODEAGENTS_CHATS_DIR`, proxies, `LANG`, …) with Homebrew's bin dirs added to `PATH`.

`Info.plist` key **`CodeAgentsRoot`** must point at the repository clone (contains `pyproject.toml`, `.venv`, `config/`). If you move the repo, reinstall the app with `scripts/install_app.sh`.

DMG packaging:

```bash
scripts/package_dmg.sh
```

→ `dist/CodeAgents.dmg`.

## CLI: `ca-services`

Same binary the app uses; useful from a shell or scripts.

Global flags:

| Flag | Meaning |
|------|---------|
| `--root` | CodeAgents repository (sets cwd for venv + `python -m codeagents.cli`). |
| `--workspace` | Agent workspace passed to `codeagents serve` (default: `~/.codeagents/launcher.toml` or `~/Documents`). |
| `--gui-dir` | Directory with `index.html` for `/ui/` (default: `<root>/gui/dist` if present). |

Commands: `start`, `stop`, `restart`, `status`, `models`, `install`, `chat`, `logs`, `chats`, `daemon`.

Ownership and lifecycle:

- **Pid files.** Every process ca-services spawns (`ollama serve`, the backend) is recorded in `.codeagents/services/{ollama,ca-serve}.pid` with its start time and command line, and runs in its own process group. `stop` only signals a pid whose live process still matches that record (so pid reuse is harmless): SIGTERM to the group, SIGKILL after ~6 s, then it waits (≤10 s) for the port to free up.
- **Never someone else's process.** An Ollama that ca-services did not start (brew service, Ollama.app) is used as is and never stopped. If the API port is busy, `GET /health` tells a CodeAgents backend apart from an unrelated program; the latter is reported (`cannot start — :8765 is in use by pid …`) and `start` exits non-zero. A backend started by an older ca-services without a pid file is recognised by its exact `-m codeagents.cli serve --port <port>` command line plus `/health`, so `restart` still works after an upgrade.
- **`restart`** = `stop` → wait until the ports are free → `start` (this is what the app's "Restart services" and the workspace picker use).
- **`daemon`** keeps the services up: it reaps exited children and respawns them with exponential backoff (2 s, 4 s, … up to 5 min; reset after a minute of healthy uptime). It logs to `.codeagents/services/daemon.log`.
- **Ollama port** comes from `$OLLAMA_HOST` (else 11434) or `--ollama-port`. The Apple-Silicon defaults (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, …) are only applied when not already set in the environment.

Example:

```bash
ca-services --root /path/to/CodeAgents --workspace /path/to/project --gui-dir /path/to/CodeAgents/gui/dist start
```

TUI **`ca`** talks to `http://127.0.0.1:8765` by default; if the app (or `ca-services start`) has started the API, **`ca` works without a separate `serve` command**.

## Logs

Under the **repository** (not the user workspace):

```text
.codeagents/services/ollama.log
.codeagents/services/ca-serve.log
.codeagents/services/daemon.log
```

A log larger than 10 MB is rotated to `<name>.log.1` (one old copy kept) when its service starts. `ca-services logs --limit N` reads only the tail of each file.

Plus JSONL logs under `.codeagents/` as documented in the architecture doc.
