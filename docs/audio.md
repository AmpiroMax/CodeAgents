# Voice and audio input

Record a voice message or attach an audio file to send it to a model with
native audio input. The chat keeps the recording for playback. A model
without audio input receives a text placeholder. Older voice messages can
also carry saved transcript text.

Audio normalization, capability detection and request encoding live in
`src/codeagents/core/audio.py`. Attachment storage lives in
`core/chat_attachments.py`, with provider adapters under
`core/runtime/providers/`. See the [Sessions API](api-sessions-v2.md#attachments-and-audio).

## Models and runtimes

| Model | Audio | Per-clip limit | Runtime |
|---|---|---|---|
| Gemma 4 E2B / E4B / 12B | yes | 30 s (we send ≤ 28 s windows) | Ollama ≥ 0.40, llama-server, mlx-vlm |
| Qwen3-Omni-30B-A3B (and Qwen2.5-Omni) | yes | long recordings (llama-server windows them) | llama-server, mlx-vlm — **not Ollama** |
| `gemma4:31b`, Gemma 4 26B | **no** | — | — |
| Anthropic (Messages API) | **no** — always a placeholder | — | — |

Whether a model can listen is decided per request, cached for 5 minutes:

1. `[models.x] caps = ["audio_in"]` in `config/models.toml` — explicit yes;
2. what the runtime reports — Ollama `POST /api/show` (`"audio"` in
   `capabilities`; reads the manifest, never loads the model), llama-server
   `GET /props` (`modalities.audio`), or the provider quirk
   `quirks.audio_in = true | false`;
3. the family table above (for runtimes that can't tell, e.g. mlx-vlm);
4. otherwise: no audio.

Ollama 0.32.5 (installed here) reports `["completion", "tools", "thinking"]`
for `gemma4:e4b-mlx-bf16` — no audio, so those chats get the placeholder.

Check without loading anything:

```bash
codeagents audio-caps                       # configured + installed audio-family models
codeagents audio-caps gemma4:e4b            # one model
curl -s -H "Authorization: Bearer $(cat ~/.codeagents/api_token)" \
  localhost:8765/audio/models               # same over HTTP
```

## Enabling it

**Ollama ≥ 0.40 + Gemma 4 E4B** (`ollama pull gemma4:e4b`): nothing to
configure — it is detected through `/api/show`. Pick the model in the chat,
or pin a profile:

```toml
[models.listen]
name = "gemma4:e4b"
context_tokens = 32768
```

**llama-server + Qwen3-Omni GGUF** (the model needs its `mmproj` file; the
file names below stand for the ones in the GGUF repo you download):

```bash
llama-server -m Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf \
  --mmproj mmproj-Qwen3-Omni-30B-A3B-Instruct.gguf \
  -c 32768 --jinja --port 8080
```

```toml
[providers.llamacpp]
kind = "openai_compat"
base_url = "http://127.0.0.1:8080/v1"
quirks = { server = "llama.cpp" }      # enables /props detection

[models.omni]
name = "qwen3-omni-30b-a3b-instruct"   # the id llama-server lists at /v1/models
provider = "llamacpp"
context_tokens = 32768
# caps = ["audio_in"]                  # only if /props does not report audio
```

Conversion needs `ffmpeg` (fallback: macOS `afconvert`, which cannot read
webm/ogg). A 16 kHz mono 16-bit WAV needs neither.

## Request flow

```
browser MediaRecorder (audio/webm;codecs=opus) / Safari (audio/mp4) / CLI file
  │  POST /chats/{id}/attachments {content_base64 | data: URL, filename?, mime?}
  ▼
<chats>/<chat_id>/attachments/a_xxx.src.webm   original (served back for playback)
                              a_xxx.wav         ffmpeg → 16 kHz mono PCM16, duration measured
  │  POST /chats/{id}/messages {text?, attachments: ["a_xxx"]}
  ▼
UserMessage [TextContent, AudioContent(path="a_xxx.wav", duration_s, …)]   (chat file)
  │  Chat.to_openai_messages()
  ▼
{"type": "input_audio", "input_audio": {"format": "wav"}, "x_audio_ref": {path, name, duration_s}}
  │  provider adapter (_prepare_audio), per request, per model
  ▼
can listen → chunks (≤ 28 s for Gemma, cut in silences found by ffmpeg
             silencedetect, else fixed windows with 1 s overlap; whole for Qwen-Omni)
   openai_compat: {"type": "input_audio", "input_audio": {"data": "<base64 WAV>", "format": "wav"}} per chunk
   ollama native: base64 WAV chunks in the message's "images" array
   + thinking off on Ollama (Gemma + audio + thinking = garbage, ollama#16584)
cannot listen → "[audio attachment: voice.webm, 12.3 s — this model cannot listen to audio]"
               + a `notice` event in the run
```

The reference part keeps base64 out of the agent's history: token estimates
count audio at 25 tokens/s, request logs show `<N chars base64>`, and the
encoded chunks are cached per file between tool turns.

CLI: `codeagents ask --model gemma4:e4b --audio question.m4a "Answer the question"`
(`--audio` repeats; the prompt is optional).

## GUI

- Click the microphone to record. Click it again or press Enter to stop.
  Esc or × cancels. The recorder accepts clips from 0.5 seconds and stops
  at 20 minutes.
- A recording can send immediately when the selected model can listen and
  the chat is ready. Otherwise it stays in the composer as an attachment.
  The paperclip accepts existing audio files.
- The composer uploads the file to `POST /chats/{id}/attachments` and
  includes the returned attachment ID in the next chat message.
- User messages show an audio player for each recording. Playback uses
  the original upload or the normalized WAV when the browser cannot decode
  the original. The model picker shows a mic glyph for models with native
  audio input.
- The macOS app requests microphone permission for its local UI origin and
  declares `NSMicrophoneUsageDescription`.

## Limits

| | |
|---|---|
| Upload | ≤ 50 MB decoded, 0.5 s … 20 min |
| Per clip | 30 s for Gemma (28 s windows), none for Qwen-Omni, 30 s for unknown models that report audio |
| Per request | the newest 300 s of a chat's recordings are replayed as audio; older ones become placeholders (the newest recording is always sent) |
| Cost | ~25 prompt tokens per second of audio (Gemma) — 1 minute ≈ 1.5k tokens |

## Known issues

- Ollama < 0.40 reports no audio for Gemma 4 (here: 0.32.5 with
  `gemma4:e4b-mlx-bf16`), so the model only sees the placeholder. After
  upgrading, check `codeagents audio-caps`; if the MLX tag still reports no
  audio, try the GGUF tag `gemma4:e4b`.
- Fixed windows overlap by 1 s, so a word at a seam can appear twice; cuts in
  silences avoid it (needs ffmpeg).
- llama-server in router mode does not report per-model modalities at
  `/props`; the family table or `caps = ["audio_in"]` decides.
- No audio output; assistant audio is not generated.
