import { Kbd } from "../design-system/primitives";
import {
  formatClock,
  isCapturing,
  type AudioDecision,
  type MicSupport,
  type RecorderState,
} from "../lib/audio";
import { IconMic, IconStop } from "./Icons";

/** Everything the composer needs to drive the microphone. */
export type VoiceControls = {
  support: MicSupport;
  state: RecorderState;
  elapsed: number;
  decision: AudioDecision;
  onStart: () => void;
  onStop: () => void;
  onCancel: () => void;
};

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
  const { canListen, hint } = voice.decision;
  return (
    <span className="mic-controls">
      <button
        aria-label={capturing ? "Stop recording" : "Record a voice message"}
        aria-pressed={capturing}
        className={`icon-button mic-button${capturing ? " recording" : ""}`}
        disabled={((disabled || !canListen) && !capturing) || processing}
        onClick={capturing ? voice.onStop : voice.onStart}
        title={capturing ? "Stop and send (Enter)" : hint}
        type="button"
      >
        {capturing ? <IconStop size={12} /> : <IconMic />}
      </button>
    </span>
  );
}

/** Status line while the mic is open or the clip is being processed. */
export function RecordingStrip({ voice }: { voice: VoiceControls }) {
  const { state } = voice;
  if (state.phase !== "requesting" && state.phase !== "recording" && state.phase !== "processing") {
    return null;
  }
  const label =
    state.phase === "requesting"
      ? "Waiting for the microphone…"
      : state.phase === "recording"
        ? "Recording a voice message"
        : "Preparing the voice message…";
  return (
    <div aria-live="polite" className={`recording-strip phase-${state.phase}`} role="status">
      <span aria-hidden className="rec-dot" />
      <span className="rec-label">{label}</span>
      {state.phase !== "requesting" ? <span className="rec-time">{formatClock(voice.elapsed)}</span> : null}
      {state.phase === "recording" ? (
        <span className="rec-hint">
          <Kbd>Enter</Kbd> send · <Kbd>Esc</Kbd> cancel
        </span>
      ) : null}
      <span className="composer-spacer" />
      {state.phase === "recording" ? (
        <button className="rec-stop" onClick={voice.onStop} type="button">
          Send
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
