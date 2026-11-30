/**
 * Sending one composer message: make sure the chat exists, upload what
 * belongs to it, then ``POST /chats/{id}/messages``.
 *
 * Everything is uploaded *after* the chat exists so it lands in the chat's
 * project: files go to ``<project root>/.codeagents/uploads/`` (legacy
 * ``POST /chat/upload`` with ``chat_id``; without it the server would use
 * its pinned workspace, which the chat's agent may not even see), and
 * recordings to the chat's ``attachments/`` folder.
 */
import { audioMimeOf, blobToDataUrl, bytesToBase64, type PendingAudio } from "./audio";
import { agentPermissionPayload } from "./agentPermissions";
import type { SendMessageBody, SessionsApi } from "./sessionsApi";

export type SubmitInput = {
  whenBusy?: SendMessageBody["when_busy"];
  permissionLevel?: SendMessageBody["permission_level"];
  /** The open chat, or ``null`` to create one first with ``createChat``. */
  chatId: string | null;
  text: string;
  files: File[];
  clips: PendingAudio[];
  mode: string;
  model: string;
};

export type SubmitDeps = {
  api: Pick<SessionsApi, "uploadFile" | "uploadAttachment" | "sendMessage">;
  /** Create the chat; called at most once, before any upload. */
  createChat: () => Promise<string>;
};

/** The message text with the saved file paths listed for the agent. */
export function withAttachedFiles(text: string, saved: readonly string[]): string {
  const trimmed = text.trim();
  if (saved.length === 0) return trimmed;
  return `${trimmed}\n\nAttached files:\n${saved.map((p) => `- ${p}`).join("\n")}`.trim();
}

async function fileToBase64(file: Blob): Promise<string> {
  return bytesToBase64(new Uint8Array(await file.arrayBuffer()));
}

/** Returns the chat the message went to. Throws on the first failure; a
 *  chat created before that failure has already been reported through
 *  ``createChat``. */
export async function submitMessage(
  deps: SubmitDeps,
  input: SubmitInput,
): Promise<{ chatId: string; text: string; queuedRunId?: string }> {
  const { api } = deps;
  const chatId = input.chatId ?? (await deps.createChat());

  const saved: string[] = [];
  for (const file of input.files) {
    try {
      // Follow-ups can be waiting while another message uploads the same basename.
      const followup = input.whenBusy !== undefined && input.whenBusy !== "reject";
      const subdir = followup ? `uploads-${crypto.getRandomValues(new Uint32Array(4)).join("-")}` : undefined;
      saved.push(await api.uploadFile(chatId, file.name, await fileToBase64(file), subdir));
    } catch (e) {
      throw new Error(`Couldn't attach ${file.name}: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  const text = withAttachedFiles(input.text, saved);

  const attachmentIds: string[] = [];
  for (const clip of input.clips) {
    const mime = audioMimeOf(clip.file);
    try {
      const att = await api.uploadAttachment(chatId, {
        content_base64: await blobToDataUrl(clip.file, mime),
        filename: clip.file.name,
        mime,
      });
      attachmentIds.push(att.attachment_id);
    } catch (e) {
      throw new Error(`Couldn't attach ${clip.file.name}: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  const body: SendMessageBody = {
    text,
    mode: input.mode,
    ...agentPermissionPayload(input.mode, input.permissionLevel),
    ...(input.whenBusy ? { when_busy: input.whenBusy } : {}),
    ...(input.model ? { model: input.model } : {}),
    ...(attachmentIds.length ? { attachments: attachmentIds } : {}),
  };
  const run = await api.sendMessage(chatId, body);
  return { chatId: run.chat_id, text, queuedRunId: run.queued ? run.run_id : undefined };
}
