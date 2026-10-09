import { Kbd } from "../design-system/primitives";
import {
  formatClock,
  isCapturing,
  type AudioDecision,
  type MicSupport,
  type RecorderState,
  type VoiceMode,
} from "../lib/audio";
import { IconMic, IconStop } from "./Icons";

/** Everything the composer needs to drive the microphone. */
export type VoiceControls = {
  support: MicSupport;
  state: RecorderState;
  elapsed: number;
  mode: VoiceMode;
  decision: AudioDecision;
  onModeChange: (mode: VoiceMode) => void;
  onStart: () => void;
  onStop: () => void;
  onCancel: () => void;
};

const MODE_TITLES: Record<VoiceMode, string> = {
  voice: "Voice message — the model hears the recording itself",
  dictation: "Dictation — the recording is transcribed into the message box",
};

function micTitle(voice: VoiceControls): string {
  if (!voice.support.available) return voice.support.reason;
  if (isCapturing(voice.state)) return `Stop and ${voice.mode === "voice" ? "send" : "insert the text"} (Enter)`;
  const action = voice.mode === "voice" ? "Record a voice message" : "Dictate";
  return voice.decision.hint ? `${action}\n${voice.decision.hint}` : action;
}

/** Mic button + the voice/dictate switch, for the composer bar. */
export function MicControls({ voice, disabled }: { voice: VoiceControls; disabled: boolean }) {
  const capturing = isCapturing(voice.state);
  const processing = voice.state.phase === "processing";
  if (!voice.support.available) {
    return (
      <span className="mic-controls" title={voice.support.reason}>
        <button
          aria-label="Microphone unavailable"
          className="icon-button mic-button"
          disabled
          type="button"
        >
          <IconMic />
        </button>
      </span>
    );
  }
  const dictationTitle = voice.decision.dictationAvailable
    ? MODE_TITLES.dictation
    : "Dictation needs a model that can listen (Gemma 4 E4B / Qwen3-Omni) — none is available";
  return (
    <span className="mic-controls">
      <button
        aria-label={capturing ? "Stop recording" : voice.mode === "voice" ? "Record a voice message" : "Dictate"}
        aria-pressed={capturing}
        className={`icon-button mic-button${capturing ? " recording" : ""}`}
        disabled={(disabled && !capturing) || processing}
        onClick={capturing ? voice.onStop : voice.onStart}
        title={micTitle(voice)}
        type="button"
      >
        {capturing ? <IconStop size={12} /> : <IconMic />}
      </button>
      <span aria-label="What the microphone does" className="voice-mode-switch" role="radiogroup">
        {(["voice", "dictation"] as const).map((m) => (
          <button
            aria-checked={voice.mode === m}
            className={`${voice.mode === m ? "active" : ""}${
              m === "voice" && voice.decision.canListen === false ? " deaf" : ""
            }`}
            disabled={capturing || processing || (m === "dictation" && !voice.decision.dictationAvailable)}
            key={m}
            onClick={() => voice.onModeChange(m)}
            role="radio"
            title={m === "voice" ? MODE_TITLES.voice : dictationTitle}
            type="button"
          >
            {m === "voice" ? "voice" : "dictate"}
          </button>
        ))}
      </span>
    </span>
  );
}

/** Status line while the mic is open or the clip is being processed. */
export function RecordingStrip({ voice }: { voice: VoiceControls }) {
  const { state } = voice;
  if (state.phase !== "requesting" && state.phase !== "recording" && state.phase !== "processing") {
    return null;
  }
  const mode = state.mode;
  const label =
    state.phase === "requesting"
      ? "Waiting for the microphone…"
      : state.phase === "recording"
        ? mode === "voice"
          ? "Recording a voice message"
          : "Dictating"
        : mode === "voice"
          ? "Preparing the voice message…"
          : "Transcribing…";
  return (
    <div aria-live="polite" className={`recording-strip phase-${state.phase}`} role="status">
      <span aria-hidden className="rec-dot" />
      <span className="rec-label">{label}</span>
      {state.phase !== "requesting" ? <span className="rec-time">{formatClock(voice.elapsed)}</span> : null}
      {state.phase === "recording" ? (
        <span className="rec-hint">
          <Kbd>Enter</Kbd> {mode === "voice" ? "send" : "insert"} · <Kbd>Esc</Kbd> cancel
        </span>
      ) : null}
      <span className="composer-spacer" />
      {state.phase === "recording" ? (
        <button className="rec-stop" onClick={voice.onStop} type="button">
          {mode === "voice" ? "Send" : "Insert"}
        </button>
      ) : null}
      <button
        aria-label="Cancel recording"
        className="rec-cancel"
        onClick={voice.onCancel}
        title="Cancel (Esc)"
        type="button"
      >
        ×
      </button>
    </div>
  );
}
