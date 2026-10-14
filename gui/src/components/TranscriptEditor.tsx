import { createContext, useContext, useEffect, useRef, useState } from "react";
import { Kbd } from "../design-system/primitives";
import type { AudioRef } from "../lib/timeline";
import { rerunErrorText, transcriptKeyAction } from "../lib/transcriptEdit";
import "./RunInsights.css";

/** What a voice message needs to offer «Исправить расшифровку». Provided by
 *  the timeline only while nothing runs in the open chat. */
export type TranscriptEditApi = {
  /** Something follows message ``index``: sending it again drops that. */
  dropsLater: (messageIndex: number) => boolean;
  submit: (req: {
    messageIndex: number;
    attachmentId: string | null;
    text: string;
    rerun: boolean;
  }) => Promise<void>;
};

export const TranscriptEditContext = createContext<TranscriptEditApi | null>(null);

/** The inline editor (presentational). */
export function TranscriptEditorView({
  draft,
  busy,
  error,
  dropsLater,
  onDraftChange,
  onResend,
  onSave,
  onCancel,
}: {
  draft: string;
  busy: boolean;
  error: string | null;
  /** Sending again removes the replies after this message. */
  dropsLater: boolean;
  onDraftChange: (value: string) => void;
  onResend: () => void;
  onSave: () => void;
  onCancel: () => void;
}) {
  const ref = useRef<HTMLTextAreaElement | null>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  }, []);
  const empty = !draft.trim();
  return (
    <div className="transcript-editor">
      <textarea
        aria-label="Расшифровка голосового сообщения"
        disabled={busy}
        onChange={(e) => onDraftChange(e.target.value)}
        onKeyDown={(e) => {
          const action = transcriptKeyAction({
            key: e.key,
            metaKey: e.metaKey,
            ctrlKey: e.ctrlKey,
            isComposing: e.nativeEvent.isComposing,
          });
          if (!action) return;
          e.preventDefault();
          e.stopPropagation();
          if (action === "cancel") onCancel();
          else if (!empty && !busy) onResend();
        }}
        ref={ref}
        rows={Math.min(8, Math.max(2, draft.split("\n").length + 1))}
        value={draft}
      />
      {dropsLater ? (
        <div className="transcript-editor-note">
          Ответы после этого сообщения будут удалены, и агент ответит заново.
        </div>
      ) : null}
      {error ? (
        <div className="transcript-editor-error" role="alert">
          {error}
        </div>
      ) : null}
      <div className="transcript-editor-actions">
        <span className="transcript-editor-hint">
          <Kbd>⌘ Enter</Kbd> отправить · <Kbd>Esc</Kbd> отмена
        </span>
        <button className="ghost" disabled={busy} onClick={onCancel} type="button">
          Отмена
        </button>
        <button
          disabled={busy || empty}
          onClick={onSave}
          title="Сохранить расшифровку, не запуская агента"
          type="button"
        >
          Сохранить
        </button>
        <button
          className="primary"
          disabled={busy || empty}
          onClick={onResend}
          title="Сохранить и запустить это сообщение заново (запись остаётся)"
          type="button"
        >
          {busy ? "Отправка…" : "Отправить заново"}
        </button>
      </div>
    </div>
  );
}

/**
 * A recording's transcript, with «Исправить расшифровку» when the message
 * is stored (``messageIndex``) and the chat is idle.
 */
export function TranscriptBlock({ clip, messageIndex }: { clip: AudioRef; messageIndex?: number }) {
  const edit = useContext(TranscriptEditContext);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const editable = !!edit && typeof messageIndex === "number" && !!clip.attachmentId;

  useEffect(() => {
    // A run started elsewhere (or the message went away): close the editor.
    if (!editable && !busy) setEditing(false);
  }, [busy, editable]);

  const submit = async (rerun: boolean) => {
    if (!edit || typeof messageIndex !== "number") return;
    setBusy(true);
    setError(null);
    try {
      await edit.submit({ messageIndex, attachmentId: clip.attachmentId, text: draft, rerun });
      setEditing(false);
    } catch (e) {
      setError(rerunErrorText(e));
    } finally {
      setBusy(false);
    }
  };

  if (editing && editable) {
    return (
      <TranscriptEditorView
        busy={busy}
        draft={draft}
        dropsLater={edit!.dropsLater(messageIndex!)}
        error={error}
        onCancel={() => {
          setEditing(false);
          setError(null);
        }}
        onDraftChange={setDraft}
        onResend={() => void submit(true)}
        onSave={() => void submit(false)}
      />
    );
  }
  if (!clip.transcript && !editable) return null;
  return (
    <div className="audio-clip-transcript-row">
      {clip.transcript ? (
        <div
          className="audio-clip-transcript"
          title={clip.transcriptEdited ? "Расшифровка исправлена вручную" : "Расшифровка речи (speech-to-text)"}
        >
          {clip.transcript}
          {clip.transcriptEdited ? <span className="transcript-edited-tag">исправлено</span> : null}
        </div>
      ) : null}
      {editable ? (
        <button
          className="transcript-edit-button"
          onClick={() => {
            setDraft(clip.transcript ?? "");
            setError(null);
            setEditing(true);
          }}
          title="Исправить текст, который распознала расшифровка, и отправить сообщение заново"
          type="button"
        >
          {clip.transcript ? "Исправить расшифровку" : "Ввести расшифровку"}
        </button>
      ) : null}
    </div>
  );
}
