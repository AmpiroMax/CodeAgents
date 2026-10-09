import { useLayoutEffect, useRef, type RefObject } from "react";
import { Kbd } from "../design-system/primitives";
import { IconPaperclip, IconSend, IconStop } from "./Icons";

const PLACEHOLDERS: Record<string, string> = {
  agent: "Ask the agent to build, fix or change something…",
  plan: "Describe what to plan…",
  ask: "Ask a question about this project…",
  research: "What should the agent research?",
};

export function Composer({
  input,
  files,
  error,
  canSend,
  running,
  mode,
  disabled,
  inputRef,
  compact,
  onInputChange,
  onFilesChange,
  onSend,
  onStop,
  onDismissError,
}: {
  input: string;
  files: File[];
  error: string | null;
  canSend: boolean;
  running: boolean;
  mode: string;
  disabled?: boolean;
  inputRef: RefObject<HTMLTextAreaElement | null>;
  compact?: boolean;
  onInputChange: (value: string) => void;
  onFilesChange: (files: File[]) => void;
  onSend: () => void;
  onStop: () => void;
  onDismissError: () => void;
}) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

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
      <div className="composer-box">
        {files.length > 0 ? (
          <div className="composer-attachments">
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
        <div className="composer-bar">
          <input
            accept="image/*,application/pdf,text/*,.md,.csv,.json"
            multiple
            onChange={(e) => {
              onFilesChange([...files, ...(e.target.files ?? [])]);
              e.target.value = "";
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
            title="Attach files"
            type="button"
          >
            <IconPaperclip />
          </button>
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
              disabled={!canSend || disabled}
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
