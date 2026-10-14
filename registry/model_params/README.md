# Model generation parameters

Per-model TOML configs that drive sampling for every chat call. Auto-created on
`ca serve` startup for any model in `ollama list`. Existing files are **never**
overwritten, so feel free to tune.

Layout:

```
config/model_params/<sanitized-name>.toml      # ":" -> "-",  "/" -> "_"
```

Reload: edits are read on every request — no restart needed.

## What each field means

| Field | Where it goes | Notes |
| --- | --- | --- |
| `temperature` | top-level | 0 = greedy, 1 = neutral, >1 = creative |
| `top_p` | top-level | nucleus sampling (0.8–0.95 typical) |
| `presence_penalty` | top-level | OpenAI-style: discourages topic repetition |
| `frequency_penalty` | top-level | OpenAI-style: discourages exact-token repetition |
| `seed` | top-level | non-zero → deterministic sampling |
| `stop` | top-level | list of stop strings |
| `num_predict` | top-level + options | `max_tokens`; -1 = until EOS |
| `top_k` | options | restrict sampling to top-K tokens |
| `min_p` | options | prune low-probability tail (Qwen3 recommends 0.0) |
| `repeat_penalty` | options | **best knob to fix loops**; 1.1 default, push to 1.2-1.3 |
| `repeat_last_n` | options | window for `repeat_penalty` |
| `num_ctx` | options | context window in tokens — **the** window of a local model (see below) |

`top-level` fields go straight into the OpenAI-compatible payload. `options`
fields are wrapped in `{"options": {...}}`.

### Context window (`num_ctx`)

`num_ctx` is the single source of truth for a local model's window: the native
Ollama adapter (`[runtime] kind = "ollama"` in `config/models.toml`) sends it,
the agent budgets the prompt against it, and `/models` reports it. Ollama's
OpenAI-compatible `/v1` endpoint ignores it (the server default applies), which
is why the default runtime uses the native API.

Ollama allocates the whole window, so keep it within memory: 32768 for the
27–31B coding models; 65536 for `gemma4:31b`, the long-read model (21.4 GiB of
Metal memory with weights, measured; Ollama's log predicts 27–29 GiB, a
conservative estimate). New files get the family's native window capped at
32768. A quarter
of the window (at most 16k) is kept free for the reply; the prompt is compacted
before it eats into that reserve.

## Where to find official recommended values

- **Hugging Face model card → `generation_config.json`**
  Most reliable source. e.g. <https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/blob/main/generation_config.json>
- **Ollama library** → click the model → **Parameters** tab.
  e.g. <https://ollama.com/library/gemma4>
- **Original repo README on GitHub** → "Recommended Sampling Parameters" or "Best Practices".
- **Unsloth docs** → curated recommended params per popular model:
  <https://docs.unsloth.ai/>
- **Qwen team posts** → "Advanced Generation Parameters" wiki pages on DeepWiki.

## Quick reference for the bundled models (October 2026)

| Model | Profiles | temp | top_p | top_k | presence | Source |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3.8:27b-mlx` | code, reasoning, vision | 0.6 | 0.95 | 20 | 0.0 | [Qwen3.8 card](https://huggingface.co/Qwen/Qwen3.8-27B) (thinking; precise coding) |
| `qwen3.6:27b-coding-nvfp4` | code_prev (fallback) | 0.6 | 0.95 | 20 | 0.0 | [Qwen3.6 model card (precise coding profile)](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| `gemma4:31b` | general | 1.0 | 0.95 | 64 | 0.0 | [Google AI Gemma 4 card](https://ai.google.dev/gemma/docs/core/model_card_4) |
| `qwen3.5:2b-q4_K_M` | fast, titles (thinking off) | 0.7 | 0.8 | 20 | 1.5 | [Qwen3.5-2B card](https://huggingface.co/Qwen/Qwen3.5-2B) (non-thinking) |
| `qwen2.5-coder:1.5b-base` | fim | 0.2 | 0.95 | 20 | 0.0 | [HF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) (no recipe; low temp for FIM) |
| `qwen3-embedding:0.6b` | embeddings | — | — | — | — | [HF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |

The thinking level is not a sampling field: it comes from the profile's
`reasoning_effort` in `config/models.toml`.

## Fighting loops

Order to try:

1. Bump `repeat_penalty` from 1.1 → 1.2 → 1.3 (don't go above 1.4).
2. Widen `repeat_last_n` to 256–512.
3. Add `presence_penalty = 0.5..1.5` (especially for Qwen3 family).
4. As a last resort, raise `temperature` slightly so sampling can escape the loop.

## CLI

```
ca params                    # list all per-model files
ca params gpt-oss:20b        # show one config
```
