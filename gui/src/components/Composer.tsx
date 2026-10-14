import { useLayoutEffect, useRef, type RefObject } from "react";
import { Kbd } from "../design-system/primitives";
import { AUDIO_ACCEPT, formatDuration, isAudioFile, isCapturing, type PendingAudio } from "../lib/audio";
import { IconPaperclip, IconSend, IconStop, IconWave } from "./Icons";
import { MicControls, RecordingStrip, type VoiceControls } from "./VoiceInput";
import "./RunInsights.css";

const PLACEHOLDERS: Record<string, string> = {
  agent: "Ask the agent to build, fix or change something…",
  plan: "Describe what to plan…",
  ask: "Ask a question about this project…",
  research: "What should the agent research?",
};

export function Composer({
  input,
  files,
  audioClips,
  error,
  canSend,
  running,
  mode,
  disabled,
  inputRef,
  compact,
  voice,
  voiceNote,
  onInputChange,
  onFilesChange,
  onAddAudio,
  onRemoveAudio,
  onSend,
  onStop,
  onDismissError,
  notice = null,
}: {
  input: string;
  files: File[];
  /** Recordings / audio files to send with the next message. */
  audioClips: PendingAudio[];
  error: string | null;
  canSend: boolean;
  running: boolean;
  mode: string;
  disabled?: boolean;
  inputRef: RefObject<HTMLTextAreaElement | null>;
  compact?: boolean;
  /** Microphone controls; ``null`` hides the mic. */
  voice: VoiceControls | null;
  /** Shown above the bar (e.g. "this model can't listen …"). */
  voiceNote: string | null;
  onInputChange: (value: string) => void;
  onFilesChange: (files: File[]) => void;
  onAddAudio: (files: File[]) => void;
  onRemoveAudio: (key: string) => void;
  onSend: () => void;
  onStop: () => void;
  onDismissError: () => void;
  /** A quiet, self-clearing line above the box (not an error). */
  notice?: string | null;
}) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const capturing = voice ? isCapturing(voice.state) : false;

  // Grow with the content up to a cap.
  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 260)}px`;
  }, [input, inputRef]);

  return (
    <footer className="composer" data-mode={mode}>
      {error ? (
        <div className="composer-error" role="alert">
          <span>{error}</span>
          <button aria-label="Dismiss" onClick={onDismissError} type="button">
            ×
          </button>
        </div>
      ) : null}
      {notice && !error ? (
        <div className="composer-notice" role="status">
          {notice}
        </div>
      ) : null}
      <div className={`composer-box${capturing ? " capturing" : ""}`}>
        {files.length > 0 || audioClips.length > 0 ? (
          <div className="composer-attachments">
            {audioClips.map((clip) => {
              const duration = formatDuration(clip.durationS);
              return (
                <span
                  className="attachment-chip audio-chip"
                  key={clip.key}
                  title={`${clip.recorded ? "Voice recording" : "Audio file"} — sent with your next message`}
                >
                  <IconWave size={12} />
                  <span className="audio-chip-name">{clip.file.name}</span>
                  {duration ? <span className="audio-chip-duration">{duration}</span> : null}
                  <button
                    aria-label={`Remove ${clip.file.name}`}
                    onClick={() => onRemoveAudio(clip.key)}
                    type="button"
                  >
                    ×
                  </button>
                </span>
              );
            })}
            {files.map((file, i) => (
              <span className="attachment-chip" key={`${file.name}-${file.size}-${i}`}>
                {file.name}
                <button
                  aria-label={`Remove ${file.name}`}
                  onClick={() => onFilesChange(files.filter((_, j) => j !== i))}
                  type="button"
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        ) : null}
        {voice ? <RecordingStrip voice={voice} /> : null}
        <textarea
          aria-label="Message"
          disabled={disabled}
          onChange={(e) => onInputChange(e.target.value)}
          onKeyDown={(e) => {
            // Enter sends; Shift+Enter (or Alt+Enter) inserts a newline.
            if (e.key !== "Enter" || e.shiftKey || e.altKey || e.nativeEvent.isComposing) return;
            e.preventDefault();
            onSend();
          }}
          placeholder={PLACEHOLDERS[mode] ?? "Message the agent…"}
          ref={inputRef}
          rows={compact ? 2 : 3}
          value={input}
        />
        {voiceNote ? (
          <div className="composer-note" role="note">
            {voiceNote}
          </div>
        ) : null}
        <div className="composer-bar">
          <input
            accept={`image/*,application/pdf,text/*,.md,.csv,.json,${AUDIO_ACCEPT}`}
            multiple
            onChange={(e) => {
              const picked = [...(e.target.files ?? [])];
              e.target.value = "";
              const audio = picked.filter(isAudioFile);
              const other = picked.filter((f) => !isAudioFile(f));
              if (audio.length) onAddAudio(audio);
              if (other.length) onFilesChange([...files, ...other]);
            }}
            ref={fileInputRef}
            style={{ display: "none" }}
            type="file"
          />
          <button
            aria-label="Attach files"
            className="icon-button"
            disabled={disabled}
            onClick={() => fileInputRef.current?.click()}
            title="Attach files (audio files go to the model as recordings)"
            type="button"
          >
            <IconPaperclip />
          </button>
          {voice ? <MicControls disabled={!!disabled} voice={voice} /> : null}
          <span className="composer-mode" title="Tab cycles the mode">
            {mode}
          </span>
          <span className="composer-spacer" />
          {compact ? null : (
            <span className="composer-hint">
              <Kbd>Enter</Kbd> send · <Kbd>⇧Enter</Kbd> newline · <Kbd>⌘K</Kbd> commands
            </span>
          )}
          {running ? (
            <button
              aria-label="Stop the run"
              className="send-button stop"
              onClick={onStop}
              title="Stop (Esc)"
              type="button"
            >
              <IconStop size={14} />
            </button>
          ) : (
            <button
              aria-label="Send"
              className="send-button"
              disabled={!canSend || disabled || capturing}
              onClick={onSend}
              title="Send (Enter)"
              type="button"
            >
              <IconSend size={14} />
            </button>
          )}
        </div>
      </div>
    </footer>
  );
}
