/**
 * «Исправить расшифровку»: correct a voice message's transcript and run it
 * again (``PATCH /chats/{id}/messages/{index}`` then ``…/rerun``,
 * docs/api-sessions-v2.md). The recording stays attached.
 */
import { agentPermissionPayload } from "./agentPermissions";
import { ApiError, BusyError, type PermissionLevel, type SendMessageResult, type SessionsApi } from "./sessionsApi";

export type TranscriptEditRequest = {
  chatId: string;
  messageIndex: number;
  /** Which recording, when the message has several. */
  attachmentId: string | null;
  text: string;
  /** Run the message again (dropping the replies after it), or only save. */
  rerun: boolean;
  mode?: string;
  permissionLevel?: PermissionLevel;
  model?: string;
};

export type TranscriptEditDeps = {
  api: Pick<SessionsApi, "setTranscript" | "rerunMessage">;
  /** Re-fetch the open chat (shows the saved transcript before the run). */
  reload?: () => Promise<void>;
};

export const EMPTY_TRANSCRIPT_MESSAGE = "Расшифровка не может быть пустой.";

/** Save the corrected transcript, then (optionally) run the message again.
 *  Returns the new run, or ``null`` when only saved. Throws on failure. */
export async function submitTranscriptEdit(
  deps: TranscriptEditDeps,
  req: TranscriptEditRequest,
): Promise<SendMessageResult | null> {
  const text = req.text.trim();
  if (!text) throw new Error(EMPTY_TRANSCRIPT_MESSAGE);
  await deps.api.setTranscript(req.chatId, req.messageIndex, text, req.attachmentId);
  await deps.reload?.().catch(() => undefined);
  if (!req.rerun) return null;
  return deps.api.rerunMessage(req.chatId, req.messageIndex, {
    ...(req.mode ? { mode: req.mode } : {}),
    ...agentPermissionPayload(req.mode, req.permissionLevel),
    ...(req.model ? { model: req.model } : {}),
  });
}

/** User-facing text for a failed edit / rerun. */
export function rerunErrorText(e: unknown): string {
  if (e instanceof BusyError) return "Чат ещё работает — дождитесь конца запуска или нажмите Stop.";
  if (e instanceof ApiError) {
    if (e.code === "message_not_found") return "Сообщение не найдено — чат изменился, откройте его заново.";
    if (e.status === 404 && (e.code === "not_found" || !e.code)) {
      return "Сервер не умеет править сообщения — обновите CodeAgents.";
    }
    return e.message;
  }
  return e instanceof Error ? e.message : String(e);
}

/** ``true`` when the server has no rerun endpoint (an older backend):
 *  callers then fall back to sending the text as a new message. */
export function isMissingEndpoint(e: unknown): boolean {
  return e instanceof ApiError && e.status === 404 && (e.code === "not_found" || !e.code);
}

/** ⌘/Ctrl+Enter sends again, Esc cancels; anything else is typing. */
export function transcriptKeyAction(event: {
  key: string;
  metaKey?: boolean;
  ctrlKey?: boolean;
  isComposing?: boolean;
}): "resend" | "cancel" | null {
  if (event.isComposing) return null;
  if (event.key === "Escape") return "cancel";
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) return "resend";
  return null;
}
