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

Pull the default lineup (`config/models.toml`):

```bash
ollama pull qwen3.8:27b-mlx           # code, reasoning, vision
ollama pull gemma4:31b                # general
ollama pull qwen3.5:2b-q4_K_M         # fast, titles, the Auto classifier
ollama pull qwen2.5-coder:1.5b-base   # fim (editor autocomplete)
ollama pull qwen3-embedding:0.6b      # embeddings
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
PYTHONPATH=src python3 -m codeagents.cli benchmark --models general fast
```

## Model Profile Rule

Model profile keys are stable agent names; the `name` field is the actual
runtime model id and can change per machine.

| Profile | Model | Thinking (`reasoning_effort`) | Used for |
|---|---|---|---|
| `general` | `gemma4:31b` | model default | world questions, Russian, writing, research |
| `code` | `qwen3.8:27b-mlx` | `medium` | agent work: features, bugs, refactors |
| `code_prev` | `qwen3.6:27b-coding-nvfp4` | model default | fallback for `code` until qwen3.8 passes the nightly suite |
| `reasoning` | `qwen3.8:27b-mlx` | `high` (→ `xhigh`) | math, proofs, hard questions |
| `vision` | `qwen3.8:27b-mlx` | `low` | screenshots, mockups, charts |
| `fast` | `qwen3.5:2b-q4_K_M` | `none` | small talk; the Auto classifier |
| `titles` | `qwen3.5:2b-q4_K_M` | `none` | chat titles (when the chat is on Auto) |
| `fim` | `qwen2.5-coder:1.5b-base` | — | fill-in-the-middle autocomplete |
| (`[runtime].embedding_model`) | `qwen3-embedding:0.6b` | — | workspace index, chat recall |

Profile keys besides `name`/`role`/`context_tokens`/`temperature`:

- `reasoning_effort` — thinking level sent when the caller asks for none
  (`none`/`low`/`medium`/`high`/`xhigh`; `think = false` also works). On
  Ollama the level is mapped to the ones the model reports in `/api/show`
  (`thinking.values`): Qwen3.8 has `low`/`medium`/`xhigh`, so `high` becomes
  `xhigh`; boolean-only models get thinking on. Qwen3.8 thinks very long by
  default — keep `code` at `low` or `medium`.
- `fallback` — profile keys or model names tried in order when the model is
  not installed (`ollama list`, cached 30 s); a model choice is never
  silently swapped otherwise.

Sampling (temperature, top_p, top_k, `num_ctx`, `num_predict`) lives in
`registry/model_params/<model>.toml`.

## Auto: which model answers (`[routing]`)

"Авто" in the GUI picker sends `model: "auto"`. The router
(`core/runtime/router.py`, rules in `core/runtime/autoroute.py`) decides per
message and the run's `model_info` event says what and why
(`{"model", "profile", "auto": true, "route", "reason"}`):

1. an explicit model choice always wins (no routing);
2. an image → `vision`; a voice message is transcribed first
   (`docs/audio.md`) and its text routed like typed text — only a recording
   without a transcript goes to a model that can listen;
3. `plan` mode → `[routing].plan_model` when set; `research` mode → `general`;
4. the text: code signals (file names, tracebacks, code blocks, "fix",
   "тест", "сайт", "игру", …) → `code`; world questions (weather, news,
   prices, "погода", "курс", "сегодня", …) → `general`; math/proofs →
   `reasoning`; a greeting on the first turn → `fast`;
5. no clear signal: a follow-up stays on the previous answer's model; else
   the `[routing].classifier` profile (`fast`, thinking off) labels it within
   `classifier_timeout` seconds; else `code` in agent mode, `general` otherwise;
6. a chosen model that is not installed is swapped for its `fallback`, then
   the default profile, then any installed chat profile.

```toml
[routing]
classifier = "fast"        # "" = rules only
classifier_timeout = 2.5
# plan_model = "architect" # see below
```

## Planning on a stronger model (`plan_model`)

Opt-in (the default stays local): plan-mode turns that did not name a model
(picker on Авто) run on `[routing].plan_model`; Build switches to agent mode
and runs on the local `code` model. An explicit model choice still wins.
Any profile works — a local one (`"general"`) or a cloud one from
`config/providers.example.toml`:

```toml
[providers.deepseek]
base_url = "https://api.deepseek.com"
api_key_env = "DEEPSEEK_API_KEY"
quirks = { reasoning_field = "reasoning_content", send_back_reasoning = true }

[models.architect]
name = "deepseek-flash"      # check the provider's model list
provider = "deepseek"
role = "planning"
context_tokens = 131072

[routing]
plan_model = "architect"
```

Plans then leave the machine: use a paid tier for private code.
