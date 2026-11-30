# Local Inference Service

This project uses one codebase for agents and direct local inference. The HTTP API and CLI both use the same Pydantic chat format from `codeagents.schemas`.

## Chat Format

All structured inference requests use:

- `Chat`
- `SystemMessage`, `UserMessage`, `AssistantMessage`, `FunctionMessage`
- typed content blocks such as `TextContent`, `FunctionCallContent`, `FunctionContent`, `FileContent`
- `InferenceRequest` and `BatchInferenceRequest`

Example request:

```json
{
  "model": "qwen_general",
  "chat": {
    "messages": [
      {
        "role": "system",
        "index": 0,
        "content": [{"type": "text", "text": "Отвечай кратко"}]
      },
      {
        "role": "user",
        "index": 1,
        "content": [{"type": "text", "text": "Оцени лог агента"}]
      }
    ],
    "meta": {"task_id": "judge-001"}
  }
}
```

## CLI

List registered models:

```bash
.venv/bin/python -m codeagents.cli model-registry
```

Register a model after downloading weights:

```bash
.venv/bin/python -m codeagents.cli model-register my_model \
  --backend llama_cpp \
  --runtime-model my-model-runtime-id \
  --profile reasoning \
  --weights-path /models/my-model.gguf \
  --source https://example.com/my-model.gguf
```

Download through a configured registry source:

```bash
.venv/bin/python -m codeagents.cli model-download qwen_general
```

Start a backend wrapper:

```bash
.venv/bin/python -m codeagents.cli model-start qwen_general
```

Run one inference request:

```bash
.venv/bin/python -m codeagents.cli infer request.json
```

Run batch inference:

```bash
.venv/bin/python -m codeagents.cli infer-batch batch.json
```

## HTTP API With requests

Start the service:

```bash
.venv/bin/python -m codeagents.cli serve --port 8765
```

Use `requests` from another script:

```python
from pathlib import Path

import requests

payload = {
    "model": "qwen_general",
    "chat": {
        "messages": [
            {
                "role": "user",
                "index": 0,
                "content": [{"type": "text", "text": "Привет"}],
            }
        ],
        "meta": {"source": "autojudge"},
    },
}

# Every endpoint but /health needs the API token the server keeps here.
token = (Path.home() / ".codeagents" / "api_token").read_text().strip()
auth = {"Authorization": f"Bearer {token}"}
response = requests.post(
    "http://127.0.0.1:8765/inference/chat", json=payload, headers=auth, timeout=120
)
print(response.json())
```

Batch endpoint:

```python
requests.post(
    "http://127.0.0.1:8765/inference/batch",
    json={"requests": [payload]},
    headers=auth,
    timeout=600,
)
```

## Live model and hardware status

`GET /runtime/models` lists models reported loaded by local runtimes and models
in use by CodeAgents. Add `?model=<profile-key>` for the selected model's
status even when it is unloaded. Context reports `requested_tokens` and
`default_tokens` separately from `effective_tokens`, the value reported by
the current runtime. Ollama's MLX runner can report a soft window through
`/api/ps`. `nominal_tokens` comes from model metadata. `engine_max_tokens`
is available when the engine enforces that metadata as a ceiling, as Ollama
does for GGUF. `safe_max_tokens` is null because the available telemetry
cannot establish a memory-safe ceiling.

`POST /runtime/context` accepts `{"model":"<profile-key>","context_window":32768}`.
Set `context_window` to `null` to restore the profile default. The preference is
saved alongside the chat and project configuration. It applies to the next
native Ollama request or the next launch of a CodeAgents-managed llama.cpp
server. Other runtimes expose their context read-only. For editable profiles,
`absolute_max_tokens` (also returned as `max_tokens`) is the upper bound
accepted by the context editor. It accounts for the API field limit, native
Ollama provider caps and available Ollama model metadata. Its source is
reported by `absolute_max_source`. Values above this bound return HTTP 400.

`POST /runtime/unload` accepts `{"model":"<runtime-name>","provider":"<id>"}`.
It unloads idle models from loopback Ollama or stops the matching llama.cpp
process started by CodeAgents. In-use models and unsupported unloads return
HTTP 409.

Memory figures are bytes. Each memory or parameter value includes a provenance
label and is marked `exact`, `estimate`, or `unknown`. Ollama's aggregate is
the runtime's reported model allocation. The weights and KV cache breakdown
can be estimated from model files and metadata. Separate input and output
allocations and live counts of routed MoE weights are unavailable through the
supported runtime APIs.

`/metrics/history` and `/metrics/stream` include `mac` with macOS thermal
state and CPU/GPU frequencies in MHz where available. Frequency is averaged
over active performance states, using performance cores for the CPU. An idle
or unavailable counter appears as `null`.

## Logging

Every direct structured inference call is written to:

```bash
.codeagents/inference.jsonl
```

This log stores the original structured request, the structured response, errors, timestamps, and metadata. It is intended as input for a future local autojudge.

Service-level requests handled by `ca serve` are written to:

```bash
.codeagents/service_requests.jsonl
```

Runtime requests sent from CodeAgents to the OpenAI-compatible local runtime are written to:

```bash
.codeagents/runtime_requests.jsonl
```

Use `ca-services logs` to inspect all service and inference logs together.
