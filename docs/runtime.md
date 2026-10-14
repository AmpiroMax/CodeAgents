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

Fairness and noise:
- The games (`retry = true` in their task files) flip pass/fail night to
  night on a single sample. A failed game gets one more attempt at the end
  of the night, at the model's own temperature, if a full 45-min slot of
  budget is left (`retry_failed` in `bench/nightly.toml`, `--no-retry`). The
  row shows `attempts` 2 and the better attempt.
- A fixed `seed` would not help: Ollama 0.40.2 ignores it on the MLX runner
  (qwen3.8, qwen3.6; same seed, different text, measured 2026-10-14); only
  GGUF models (gemma4) repeat.
- From half of a task's time limit on, each agent request ends with a
  harness note on the minutes used and left (`time_notes` in `run.json`).
- The citation grader caches arXiv lookups in
  `~/.cache/codeagents/arxiv.sqlite3` and reads arxiv.org/abs pages when the
  API rate-limits.

```bash
.venv/bin/python scripts/nightly.py --list                    # tasks
.venv/bin/python scripts/nightly.py --dry-run --tasks bugfix  # fake model, no Ollama
.venv/bin/python scripts/nightly.py --attempts 3              # best-of-3 at temperature 0.7
```

## Scheduled Jobs and Background Processes

`codeagents jobs` runs shell / CLI commands on a schedule. A launchd agent
(`~/Library/LaunchAgents/com.codeagents.jobs.plist`) calls `codeagents jobs
run` every 15 minutes and at login. Each call starts the jobs that are due as
detached `codeagents jobs exec <name>` processes. A run missed while the Mac
slept happens once on wake. `max_delay` drops a catch-up that would be too
late. A cron job that is new, rescheduled or switched back on waits for its
next slot instead of catching up on earlier ones.

**Waiting instead of starting.** `require_ac = true` holds a due cron run
while the Mac is on battery (it is not marked failed or missed; the next
tick asks again). A catch-up — a run more than 30 minutes late — of a job
with `catchup_before = "HH:MM"` starts only before that local time, and with
`catchup_idle = "30m"` also later, once nobody has touched keyboard or mouse
for that long (`ioreg` HIDIdleTime). Until then `jobs run` logs
`waiting (reason=…)` and `jobs list --json` / `GET /jobs` show `waiting`.
The shipped `nightly-regression` uses all three with `max_delay = "16h"`: on
2026-10-14 the Mac slept on battery through 02:00, woke at 07:51, and the
old `max_delay = "3h"` recorded the night as missed. Now such a morning
starts the suite on AC before 09:00; after 09:00 it waits until the user has
been away for 30 minutes, and gives up at 18:00. Existing users keep their
copy in `.codeagents/jobs/jobs.toml`; apply it with
`codeagents jobs edit nightly-regression --max-delay 16h --require-ac yes
--catchup-before 09:00 --catchup-idle 30m`.

**Where things live.** The jobs are in the user's
`.codeagents/jobs/jobs.toml`, next to `state.json`, `logs/<name>.log` and
`locks/`. On first use the file is seeded from the shipped
`registry/jobs.toml`, `enabled` flags included. The shipped file is never
rewritten. Edits validate the whole job with the scheduler's parser and then
replace the file atomically. Comments written next to jobs are not kept.
`CODEAGENTS_JOBS_DIR`, `CODEAGENTS_JOBS_FILE` and `CODEAGENTS_JOBS_SEED`
point the scheduler elsewhere, as the tests do.

**One run at a time.** Every start goes through the job's lock, whether it
comes from the scheduler, «Запустить сейчас» / `jobs start` or `jobs exec`.
The launcher takes the lock before it spawns `jobs exec` and hands the
descriptor down, so a second start is refused even while the first one is
still booting. Stopping a job sends SIGTERM to `jobs exec`. It sends SIGTERM to
the job's process group and SIGKILL 5 s later, records the outcome `stopped`
and releases the lock. If `jobs exec` itself hangs, both it and the group are
killed. A job cannot be removed while it runs.

Job statuses: `running`, `ok`, `failed` (also timeouts and interrupted runs),
`missed`, `stopped`, `never` (never run) and `off` (disabled).

```bash
codeagents jobs list [--json]                  # status, last / next run, launchd state
codeagents jobs add backup -c "tar czf ~/b.tgz notes" --cron "30 7 * * *" \
    [-d "description"] [--timeout 20m] [--max-delay 3h] [--env K=V] [--disabled]
codeagents jobs add ping -c "curl -s localhost:8000/health" --every 30m
codeagents jobs edit backup --every 2h --timeout 0      # only the options given; 0 = no timeout
codeagents jobs edit nightly-regression --require-ac yes --catchup-before 09:00 --catchup-idle 30m
codeagents jobs enable|disable|start|stop|remove backup
codeagents jobs log backup -n 100
codeagents jobs exec backup                    # foreground, under the same lock
codeagents jobs run [--dry-run] [--wait] [--job NAME --force]
codeagents jobs install [--interval 900] | uninstall
```

**GUI.** The «Фоновые задачи» panel opens from the command palette
(«Фоновые задачи…»), from the pill in the chat header that counts what is
running, and from «Расписание…» in the news feed.

- Tab «По расписанию» shows the launchd agent with an on/off switch. For each
  job it shows the schedule in words, a status pill and the last and next
  run. Row buttons: enable switch, «Запустить сейчас», «Остановить», «Лог»
  (a live tail), «Изменить» and «Удалить» (with inline confirmation). «Новая
  задача» opens a form for interval, daily, weekday or raw cron schedules.
- Tab «Процессы агентов» lists the agents' `bash background=true` processes
  across all chats, with «Лог» and «Остановить».

The panel polls every 3 s and the header pill every 15 s. The GUI cannot start
arbitrary processes; agents start them, and user-made background work is a
job.

**HTTP.** All of these need the API token. Errors are `{error, message,
field?}`.

| Method | Path | |
|---|---|---|
| GET | `/jobs` | `{jobs, running, launchd, file}`; rows add `status`, `every`/`cron`, `timeout`, `pid`, `running_since` |
| POST | `/jobs` | `{name, command, every \| cron, description?, timeout?, max_delay?, require_ac?, catchup_before?, catchup_idle?, cwd?, env?, enabled?}` → 201; 400 with `field`, 409 `job_exists` |
| PATCH | `/jobs/{name}` | any of those fields; the name cannot change |
| DELETE | `/jobs/{name}` | 409 `job_running` while it runs |
| POST | `/jobs/{name}/run` | start now (detached); 409 `job_running` |
| POST | `/jobs/{name}/stop` | SIGTERM → SIGKILL the process group; 409 `job_not_running` |
| GET | `/jobs/{name}/log?lines=N` | tail of the log (≤ 2000 lines) |
| GET / POST | `/jobs/scheduler` | launchd agent state / `{installed: bool, interval?}` |
| GET | `/processes` | agent background processes: id, chat id + title, command, cwd, pid, status, ports, started, last line |
| GET | `/processes/{id}/log?lines=N` | tail of the process output |
| POST | `/processes/{id}/kill` | stop it and its children |

Agents get no tool for jobs: a job runs any command without approval, so only
the user creates or changes them. The jobs file sits under `.codeagents/`,
which agent file tools refuse to modify and which the bash sandbox mounts
read-only.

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

Profile keys besides `name`/`role`/`temperature` (and `context_tokens`, which
only cloud profiles state: a local model's window is `num_ctx` in its
`registry/model_params` file):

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
