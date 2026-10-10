# Local Runtime Setup

The agent core talks to local models through an OpenAI-compatible API.

Default endpoint:

```bash
http://localhost:11434/v1
```

This matches Ollama's OpenAI-compatible endpoint. llama.cpp server and MLX wrappers can also be used if they expose compatible `/v1/chat/completions` and `/v1/models` routes.

## Ollama MVP

Start Ollama:

```bash
ollama serve
```

Pull candidate models:

```bash
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5:14b
ollama pull deepseek-r1:14b
```

Then update `config/models.toml` so model profile names match the ids returned by:

```bash
PYTHONPATH=src python3 -m codeagents.cli runtime
```

## llama.cpp Server

Example shape:

```bash
llama-server \
  --model /path/to/model.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 32768 \
  --jinja
```

Then set:

```toml
[runtime]
base_url = "http://localhost:8080/v1"
```

## MLX

Use MLX when a model has good MLX quantization and the server wrapper exposes an OpenAI-compatible API. Keep the agent-side config unchanged except for `base_url` and model ids.

## Runtime Commands

```bash
PYTHONPATH=src python3 -m codeagents.cli runtime
PYTHONPATH=src python3 -m codeagents.cli ask "Привет"
PYTHONPATH=src python3 -m codeagents.cli bench nightly --models gpt-oss:20b --tasks bugfix,weather_probe
```

## Nightly Regression Suite

`codeagents bench nightly` (or `scripts/nightly.py`) runs the tasks in
`bench/tasks/*.toml` — Pac-Man and Tetris (browser check), the dexterous
literature review (arXiv citation check), the weather question in every mode
(must use the web, not refuse), a loop trap and a pytest bug fix — against the
models in `bench/nightly.toml`, one attempt at a time, each in a fresh
workspace under `sandbox-exec`. It holds a `caffeinate` assertion, refuses to
start on battery, pauses while `pmset -g therm` reports throttling and keeps
to a total budget. Results land in `bench_runs/<date>-nightly/`
(`results.jsonl`, `summary.md`, `summary.html`) with a diff against the
previous night; a regression posts a macOS notification.

```bash
.venv/bin/python scripts/nightly.py --list                    # tasks
.venv/bin/python scripts/nightly.py --dry-run --tasks bugfix  # fake model, no Ollama
.venv/bin/python scripts/nightly.py --attempts 3              # best-of-3 at temperature 0.7
```

## Model Profile Rule

Model profile keys are stable agent names: `general`, `code`, `code_fast`, `reasoning`.

The `name` field is the actual runtime model id and can change per machine.
