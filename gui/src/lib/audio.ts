/**
 * Audio input for the composer (docs/audio.md, docs/api-sessions-v2.md →
 * *Attachments and audio*): the recording state machine, data-URL helpers,
 * recorder MIME selection and the "voice message vs. dictation" decision.
 *
 * Everything here is pure (no DOM, no MediaRecorder) so it runs under
 * vitest; ``hooks/useVoiceRecorder.ts`` wires it to the browser.
 */

/** What the backend returns for an upload (``POST /chats/{id}/attachments``). */
export type Attachment = {
  attachment_id: string;
  kind: "audio";
  name: string;
  mime: string;
  bytes: number;
  duration_s: number | null;
};

/** ``voice``: the model hears the recording itself; ``dictation``: the
 *  recording is transcribed into the composer. */
export type VoiceMode = "voice" | "dictation";

/** A recording or audio file waiting in the composer. It is uploaded when
 *  the message is sent (an upload needs the chat, which a draft may not
 *  have yet). */
export type PendingAudio = {
  key: string;
  file: File;
  durationS: number | null;
  recorded: boolean;
};

// ── recording state machine ──────────────────────────────────────────

/** The server rejects shorter clips (0.5 s … 20 min). */
export const MIN_RECORDING_MS = 500;
export const MAX_RECORDING_MS = 20 * 60 * 1000;

export type RecorderState =
  | { phase: "idle" }
  /** Waiting for ``getUserMedia`` (the permission prompt may be up). */
  | { phase: "requesting"; mode: VoiceMode }
  | { phase: "recording"; mode: VoiceMode; startedAt: number }
  /** Stopped; the clip is being uploaded or transcribed. */
  | { phase: "processing"; mode: VoiceMode; durationMs: number }
  | { phase: "error"; message: string };

export type RecorderEvent =
  | { type: "start"; mode: VoiceMode }
  | { type: "granted"; at: number }
  | { type: "denied"; message: string }
  | { type: "stop"; at: number }
  | { type: "cancel" }
  | { type: "done" }
  | { type: "failed"; message: string }
  | { type: "dismiss" };

export const IDLE_RECORDER: RecorderState = { phase: "idle" };

export const TOO_SHORT_MESSAGE = "Recording too short — keep recording for at least half a second.";

/** Pure transition function. Events that make no sense in the current
 *  phase are ignored (the same object is returned). */
export function recorderReducer(state: RecorderState, event: RecorderEvent): RecorderState {
  switch (event.type) {
    case "start":
      return state.phase === "idle" || state.phase === "error"
        ? { phase: "requesting", mode: event.mode }
        : state;
    case "granted":
      return state.phase === "requesting"
        ? { phase: "recording", mode: state.mode, startedAt: event.at }
        : state;
    case "denied":
      return state.phase === "requesting" ? { phase: "error", message: event.message } : state;
    case "stop": {
      if (state.phase !== "recording") return state;
      const durationMs = Math.max(0, event.at - state.startedAt);
      if (durationMs < MIN_RECORDING_MS) return { phase: "error", message: TOO_SHORT_MESSAGE };
      return { phase: "processing", mode: state.mode, durationMs };
    }
    case "cancel":
      return state.phase === "idle" ? state : IDLE_RECORDER;
    case "done":
      return state.phase === "processing" ? IDLE_RECORDER : state;
    case "failed":
      return state.phase === "processing" || state.phase === "recording"
        ? { phase: "error", message: event.message }
        : state;
    case "dismiss":
      return state.phase === "error" ? IDLE_RECORDER : state;
  }
}

/** The microphone is (being) captured — the mic button shows "stop". */
export function isCapturing(state: RecorderState): boolean {
  return state.phase === "requesting" || state.phase === "recording";
}

export function elapsedMs(state: RecorderState, now: number): number {
  if (state.phase === "recording") return Math.max(0, now - state.startedAt);
  if (state.phase === "processing") return state.durationMs;
  return 0;
}

/** ``7300`` → ``"0:07"``, ``83000`` → ``"1:23"``, ``3725000`` → ``"1:02:05"``. */
export function formatClock(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

/** Clip length for chips and players; ``null`` when unknown. */
export function formatDuration(seconds: number | null | undefined): string | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) return null;
  if (seconds < 10) return `${seconds.toFixed(1)} s`;
  return formatClock(seconds * 1000);
}

// ── recorder MIME / file names ───────────────────────────────────────

/** In preference order: Chrome/Firefox record webm/opus, Safari/WKWebView mp4/aac. */
export const RECORDER_MIME_CANDIDATES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/mp4",
  "audio/ogg;codecs=opus",
  "audio/aac",
] as const;

/** First supported candidate, or ``""`` to let the browser choose. */
export function pickRecorderMime(isSupported: (mime: string) => boolean): string {
  for (const mime of RECORDER_MIME_CANDIDATES) {
    try {
      if (isSupported(mime)) return mime;
    } catch {
      // isTypeSupported may throw on exotic strings — try the next one
    }
  }
  return "";
}

/** ``"audio/webm;codecs=opus"`` → ``"audio/webm"``. */
export function baseMime(mime: string | null | undefined): string {
  return (mime ?? "").split(";", 1)[0]!.trim().toLowerCase();
}

const EXT_BY_MIME: Record<string, string> = {
  "audio/webm": "webm",
  "video/webm": "webm",
  "audio/mp4": "m4a",
  "audio/x-m4a": "m4a",
  "audio/m4a": "m4a",
  "audio/aac": "aac",
  "audio/ogg": "ogg",
  "audio/opus": "opus",
  "audio/wav": "wav",
  "audio/x-wav": "wav",
  "audio/wave": "wav",
  "audio/mpeg": "mp3",
  "audio/mp3": "mp3",
  "audio/flac": "flac",
  "audio/x-flac": "flac",
  "audio/aiff": "aiff",
  "audio/x-aiff": "aiff",
};

export function extensionForMime(mime: string | null | undefined): string {
  return EXT_BY_MIME[baseMime(mime)] ?? "webm";
}

/** ``voice-2026-10-10-0112.webm`` (local time). */
export function recordingFilename(mime: string, date: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  const stamp =
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
  return `voice-${stamp}.${extensionForMime(mime)}`;
}

const AUDIO_EXTENSIONS: Record<string, string> = {
  wav: "audio/wav",
  mp3: "audio/mpeg",
  m4a: "audio/mp4",
  aac: "audio/aac",
  ogg: "audio/ogg",
  oga: "audio/ogg",
  opus: "audio/opus",
  webm: "audio/webm",
  flac: "audio/flac",
  aif: "audio/aiff",
  aiff: "audio/aiff",
  caf: "audio/x-caf",
};

function extensionOf(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot + 1).toLowerCase() : "";
}

/** Audio goes to ``POST /chats/{id}/attachments``; everything else keeps
 *  the old ``/chat/upload`` path. */
export function isAudioFile(file: { name: string; type: string }): boolean {
  const type = baseMime(file.type);
  if (type.startsWith("audio/")) return true;
  // Browsers report .webm/.ogg as video/* and unknown files as "" or
  // octet-stream; trust an audio extension then.
  const loose =
    !type || type === "application/octet-stream" || type === "video/webm" || type === "video/ogg";
  return loose && extensionOf(file.name) in AUDIO_EXTENSIONS;
}

/** The file's own audio type, else one guessed from its extension. */
export function audioMimeOf(file: { name: string; type: string }): string {
  const type = baseMime(file.type);
  if (type.startsWith("audio/")) return type;
  return AUDIO_EXTENSIONS[extensionOf(file.name)] ?? (type || "application/octet-stream");
}

/** ``accept`` list for the paperclip's file input. */
export const AUDIO_ACCEPT = `audio/*,${Object.keys(AUDIO_EXTENSIONS)
  .map((e) => `.${e}`)
  .join(",")}`;

// ── base64 / data URLs ───────────────────────────────────────────────

export function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const CHUNK = 0x8000; // keep String.fromCharCode's argument list small
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(binary);
}

export function toDataUrl(mime: string, base64: string): string {
  return `data:${mime || "application/octet-stream"};base64,${base64}`;
}

export function isDataUrl(value: string): boolean {
  return /^data:[^,]*;base64,/i.test(value.trim());
}

/** ``data:audio/webm;codecs=opus;base64,AAAA`` → ``{mime: "audio/webm", base64: "AAAA"}``. */
export function splitDataUrl(value: string): { mime: string; base64: string } | null {
  const text = value.trim();
  const comma = text.indexOf(",");
  if (!/^data:/i.test(text) || comma < 0) return null;
  const header = text.slice(5, comma);
  if (!/;base64$/i.test(header) && !/;base64;/i.test(header)) return null;
  return { mime: baseMime(header), base64: text.slice(comma + 1) };
}

/** A ``Blob``/``File`` as a data URL — what ``content_base64`` accepts.
 *  Uses ``arrayBuffer`` (not ``FileReader``) so it also runs in tests. */
export async function blobToDataUrl(blob: Blob, mime?: string): Promise<string> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  return toDataUrl(mime || blob.type, bytesToBase64(bytes));
}

// ── capabilities: voice message or dictation? ────────────────────────

/** One row of ``GET /audio/models``. */
export type AudioModelRow = {
  key: string;
  name: string;
  provider: string;
  can_listen: boolean;
  max_clip_s: number | null;
  source: string;
};

export type AudioModelsResult = {
  models: AudioModelRow[];
  transcribe_model: string | null;
  /** Server-side speech-to-text (``[stt]``): voice messages reach every
   *  model as a transcript. ``null``/absent on older servers. */
  stt?: { engine: string; model: string } | null;
};

export type AudioDecision = {
  /** ``null`` while unknown (loading, old backend, error). */
  canListen: boolean | null;
  /** What the mic does unless the user picked the other mode. */
  defaultMode: VoiceMode;
  /** ``false`` when the server said no model can transcribe. */
  dictationAvailable: boolean;
  /** Shown next to the mic (tooltip) and when a voice message would only
   *  reach the model as a text placeholder. */
  hint: string | null;
  /** Shown while audio is attached to a message for a model that can't
   *  listen (dictation is no remedy for an attached file). */
  attachedHint: string | null;
};

const SUGGESTED_LISTENERS = "Gemma 4 E4B / Qwen3-Omni";

/**
 * Decide what the mic should do for the selected model.
 *
 * - can listen → voice message (the model hears the recording natively);
 * - cannot, but some model can → dictation by default, plus a hint naming
 *   models that can listen;
 * - nothing can listen → voice message still works (the model gets a text
 *   placeholder), dictation is unavailable;
 * - unknown → voice message (the server degrades gracefully).
 */
export function decideAudio(input: {
  model: string;
  caps: AudioModelRow | null;
  catalog: AudioModelsResult | null;
}): AudioDecision {
  const { caps, catalog } = input;
  const label =
    input.model === "auto" ? "the model Auto picks" : input.model || caps?.name || "the default model";
  const listeners = (catalog?.models ?? []).filter((m) => m.can_listen).map((m) => m.name);
  const uniqueListeners = [...new Set(listeners)];
  const dictationAvailable = catalog ? catalog.transcribe_model !== null : true;
  if (!caps) {
    return { canListen: null, defaultMode: "voice", dictationAvailable, hint: null, attachedHint: null };
  }
  if (caps.can_listen) {
    const clip = caps.max_clip_s ? ` (in ${Math.round(caps.max_clip_s)} s windows)` : "";
    return {
      canListen: true,
      defaultMode: "voice",
      dictationAvailable,
      hint: `${label} listens to voice messages${clip}.`,
      attachedHint: null,
    };
  }
  if (catalog?.stt) {
    // The server transcribes first; the model answers the text.
    return {
      canListen: false,
      defaultMode: "voice",
      dictationAvailable: true,
      hint: `Voice messages are transcribed (${catalog.stt.engine}) and sent to ${label} as text.`,
      attachedHint: null,
    };
  }
  if (catalog && catalog.transcribe_model === null) {
    return {
      canListen: false,
      defaultMode: "voice",
      dictationAvailable: false,
      hint:
        `No model here can listen to audio — ${label} gets a text placeholder for voice messages. ` +
        `Install ${SUGGESTED_LISTENERS} to enable listening and dictation (docs/audio.md).`,
      attachedHint:
        `${label} can't listen — attached audio reaches it only as a text placeholder ` +
        `(install ${SUGGESTED_LISTENERS} to change that).`,
    };
  }
  const suggest = uniqueListeners.length ? uniqueListeners.slice(0, 2).join(" / ") : SUGGESTED_LISTENERS;
  return {
    canListen: false,
    defaultMode: "dictation",
    dictationAvailable,
    hint: `${label} can't listen — switch to ${suggest}, or use dictation.`,
    attachedHint: `${label} can't listen — attached audio reaches it only as a text placeholder; switch to ${suggest}.`,
  };
}

/** The row of ``/audio/models`` describing ``model`` (key or runtime name). */
export function findAudioRow(rows: AudioModelRow[], model: string): AudioModelRow | null {
  if (!model) return null;
  return rows.find((r) => r.key === model) ?? rows.find((r) => r.name === model) ?? null;
}

/** User-facing text for a failed ``POST /audio/transcribe``. */
export function transcribeErrorMessage(status: number, code: string, message: string): string {
  if (code === "no_audio_model" || status === 503) {
    return (
      "No model here can transcribe audio. Install Gemma 4 E4B (Ollama ≥ 0.40) or run Qwen3-Omni " +
      "in llama-server — see docs/audio.md."
    );
  }
  if (code === "model_cannot_listen") {
    return `${message || "This model can't listen to audio."} Pick a model with the mic glyph for dictation.`;
  }
  if (status === 404) {
    return "This server has no dictation endpoint (POST /audio/transcribe) — update CodeAgents.";
  }
  return `Transcription failed: ${message || `HTTP ${status}`}`;
}

/**
 * ``model`` for ``POST /audio/transcribe``. The server's speech-to-text
 * engine (``[stt]``, what voice messages use) is preferred whenever it
 * exists; otherwise a selected model that can listen transcribes, and
 * without one the server picks a listener (``null`` = leave it out).
 */
export function dictationModel(input: {
  selected: string;
  canListen: boolean | null;
  hasStt: boolean;
}): string | null {
  if (input.hasStt || !input.selected || input.canListen !== true) return null;
  return input.selected;
}

/** Insert dictated text into a draft: a space (not a blank line) between. */
export function appendDictation(draft: string, text: string): string {
  const t = text.trim();
  if (!t) return draft;
  if (!draft.trim()) return t;
  return /\s$/.test(draft) ? `${draft}${t}` : `${draft} ${t}`;
}

// ── microphone availability ──────────────────────────────────────────

export type MicSupport = { available: true } | { available: false; reason: string };

export type MicEnvironment = {
  hasGetUserMedia: boolean;
  hasMediaRecorder: boolean;
  secureContext: boolean;
  /** ``document.featurePolicy.allowsFeature("microphone")`` where known. */
  policyAllows: boolean | null;
  embedded: boolean;
};

export function micSupport(env: MicEnvironment): MicSupport {
  const where = env.embedded ? "inside the editor's webview" : "in this browser";
  if (!env.secureContext) {
    return { available: false, reason: "The microphone needs a secure page (https or 127.0.0.1)." };
  }
  if (!env.hasGetUserMedia || env.policyAllows === false) {
    return {
      available: false,
      reason: `The microphone isn't available ${where} — attach an audio file instead (or open the CodeAgents app).`,
    };
  }
  if (!env.hasMediaRecorder) {
    return { available: false, reason: `Recording isn't supported ${where} — attach an audio file instead.` };
  }
  return { available: true };
}

/** Human message for a ``getUserMedia`` rejection; ``blocked`` = don't offer the mic again. */
export function describeMicError(name: string, message: string): { message: string; blocked: boolean } {
  if (name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError") {
    return {
      message:
        "Microphone access was denied. Allow it in System Settings → Privacy & Security → Microphone (or the browser's site settings), or attach an audio file.",
      blocked: true,
    };
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return { message: "No microphone found.", blocked: false };
  }
  if (name === "NotReadableError") {
    return { message: "The microphone is busy or unavailable (another app may be using it).", blocked: false };
  }
  return { message: `Couldn't start recording: ${message || name || "unknown error"}`, blocked: false };
}
