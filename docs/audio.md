# Voice and audio input

A voice message is **transcribed first** (speech-to-text), and the text goes
to the chosen model — or, on Авто, to the model the router picks for it
(`docs/runtime.md`). The user message keeps the recording plus the
transcript: the chat shows it, chat titles use it, and models that can't
listen get it instead of a placeholder. Models with their own audio encoders
(Gemma 4 E2B/E4B, Qwen3-Omni) still hear the recording itself when chosen.

Code: `src/codeagents/core/stt.py` (speech-to-text engines),
`core/audio.py` (conversion, chunking, capability table, wire parts),
`core/chat_attachments.py` (storage), the provider adapters in
`core/runtime/providers/`, HTTP in `surfaces/http/server.py`. API shapes:
`docs/api-sessions-v2.md` → *Attachments and audio*.

## Speech-to-text (`[stt]`)

```toml
[stt]
engine = "auto"            # auto | qwen3-asr | gigaam | native | off
qwen3_asr_model = "mlx-community/Qwen3-ASR-1.7B-8bit"
language = ""              # "" = detect; "ru", "en", ...
keep_loaded_s = 300        # idle seconds before the in-process model is freed
```

| Engine | Model | Notes |
|---|---|---|
| `qwen3-asr` | Qwen3-ASR-1.7B on MLX (`pip install 'codeagents[stt]'` → `mlx-qwen3-asr`) | Russian + English with punctuation. The 8-bit weights (2.5 GB, same output as fp16 `Qwen/Qwen3-ASR-1.7B`) download from Hugging Face on first use. Here: «Алло, привет. Слушай, можешь мне найти погоду в Москве за сегодня?» transcribed exactly, 0.2–0.5 s per clip once loaded (load 1.7 s). |
| `gigaam` | GigaAM-v3 (`ai-sage/GigaAM-v3`, MIT) | Russian only, best Russian WER. Offered only when `torch` and `gigaam` are already installed (CodeAgents never pulls torch in). Recordings over 25 s are cut into windows. |
| `native` | an audio-capable chat model (`gemma4:e4b`, `[stt].native_model`) | the pre-STT path; last resort of `auto`. |

`auto` tries Qwen3-ASR, then GigaAM, then the native model, and falls
through on errors. The transcript is stored in the message
(`{"type": "audio", ..., "audio": "<transcript>"}`) and in the attachment's
metadata (`transcript`, `transcript_engine`), so a recording is never
transcribed twice; a run streams it as
`{"type": "transcript", "attachment_id", "text", "engine", "model"}` before
`model_info`. When the user explicitly picked a model that listens, only an
in-process engine runs (the native one would repeat what the model hears).
`POST /audio/transcribe` (dictation) uses the same engines unless the request
names a model; `GET /audio/models` reports `"stt": {"engine", "model"}`.

A misheard transcript can be corrected:
`PATCH /chats/{id}/messages/{index}` `{transcript}` stores the fix
(`meta.transcript_edited`, the STT text kept in `meta.transcript_original`),
and `POST /chats/{id}/messages/{index}/rerun` runs the message again
(docs/api-sessions-v2.md). Models that can't listen get the corrected text
as `[voice message: …; transcript corrected by the user]`; models that
listen still hear the recording and get the correction as a text part
after it.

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

`POST /audio/transcribe` (dictation in the GUI) sends the clip with a
"transcribe verbatim" prompt to the requested model or the first model that
can listen, with thinking off, and returns `{text, model, duration_s}`; `503
{error: "no_audio_model"}` when none can.

CLI: `codeagents ask --model gemma4:e4b --audio question.m4a "Answer the question"`
(`--audio` repeats; the prompt is optional).

## GUI

The composer has a mic button with a `voice | dictate` switch
(`gui/src/hooks/useVoiceRecorder.ts`, `gui/src/lib/audio.ts`):

- **voice**: click the mic (or press Enter) to stop. The recording is sent
  right away as a voice message along with any typed text: it is uploaded to
  `POST /chats/{id}/attachments`, then sent as `attachments: [id]`. If a run
  is still going, it waits as a chip until the next message.
- **dictate**: the recording goes to `POST /audio/transcribe` and the text
  lands in the composer. With a speech-to-text engine the request names no
  model, so dictation uses the same engine as voice messages; otherwise a
  selected model that listens transcribes.
- Esc or × cancels. Recordings shorter than 0.5 s are rejected in the
  browser, and recording stops by itself at 20 min.
- The default comes from `GET /audio/models`. With a speech-to-text engine
  (`stt` in the answer) every model gets voice messages, as a transcript.
  Without one: a model that can listen gets voice messages; a model that
  can't gets dictation, plus a hint naming models that can. When nothing can
  listen, voice messages still work: the model gets a placeholder, and
  dictation is disabled. A `503 no_audio_model` from `/audio/transcribe`
  shows install instructions.
- While a run streams, the transcript appears as a `transcript:` row; once
  the chat reloads it sits under the recording's player.
- «Исправить расшифровку» under a stored voice message (while nothing runs)
  opens an editor: «Отправить заново» (⌘Enter) saves the text and runs the
  message again — replies after it are dropped, the recording stays —
  and «Сохранить» only saves. A corrected transcript is marked «исправлено».
- Audio files picked with the paperclip become chips and use the same upload
  path. User messages show an `<audio>` player for each recording, using the
  original file or `?format=wav` when the browser can't decode it.
- The model picker groups models by provider. Cloud models get a `cloud`
  badge, and models that can listen get a mic glyph.
- In the VS Code / Cursor webview, `getUserMedia` is usually blocked. The
  mic is then disabled with a tooltip, and attaching files still works. The
  macOS app grants the microphone to its own origin
  (`http://127.0.0.1:8765`) and declares `NSMicrophoneUsageDescription`.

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
- `POST /audio/transcribe` on an `openai_compat` provider is one non-streaming
  request (`quirks.request_timeout`, default 120 s) — very long recordings
  may need a larger timeout.
- Russian recognition quality of Gemma 4 / Qwen3-Omni is unmeasured here;
  Qwen3-ASR-1.7B transcribed the one clip with a known text exactly and 4
  more Russian clips plausibly (plan: ~50 clips vs.
  GigaAM-v3, see `docs/architecture-v2-proposal.md` §6).
- No audio output; assistant audio is not generated.

## Live check (when the GPU is free)

```bash
say -o /tmp/q.aiff "What is the capital of France?"          # macOS TTS sample
codeagents audio-caps gemma4:e4b
codeagents ask --model gemma4:e4b --audio /tmp/q.aiff "Answer the question in the recording."

# over HTTP (server on 8765; every endpoint but /health needs the API token)
AUTH="Authorization: Bearer $(cat ~/.codeagents/api_token)"
CHAT=$(curl -s -H "$AUTH" -X POST localhost:8765/chats -H 'Content-Type: application/json' \
  -d '{"title":"voice"}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["chat"]["id"])')
ATT=$(curl -s -H "$AUTH" -X POST localhost:8765/chats/$CHAT/attachments -H 'Content-Type: application/json' \
  -d "{\"filename\":\"q.aiff\",\"content_base64\":\"$(base64 -i /tmp/q.aiff)\"}")
echo "$ATT"
ID=$(echo "$ATT" | python3 -c 'import json,sys; print(json.load(sys.stdin)["attachment_id"])')
curl -s -H "$AUTH" -X POST localhost:8765/chats/$CHAT/messages -H 'Content-Type: application/json' \
  -d "{\"model\":\"gemma4:e4b\",\"mode\":\"ask\",\"attachments\":[\"$ID\"]}"
curl -sN -H "$AUTH" "localhost:8765/chats/$CHAT/events?after=0"
curl -s -H "$AUTH" -X POST localhost:8765/audio/transcribe -H 'Content-Type: application/json' \
  -d "{\"filename\":\"q.aiff\",\"content_base64\":\"$(base64 -i /tmp/q.aiff)\"}"
```
