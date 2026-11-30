/**
 * Typed client for the Sessions API v2 (see ``docs/api-sessions-v2.md``):
 * projects, server-owned runs, per-chat event replay and the global
 * session-status stream.
 *
 * The app talks to the backend exclusively through the ``SessionsApi``
 * interface so the in-memory mock (``sessionsMock.ts``) can stand in for
 * tests and for ``npm run dev`` without a backend.
 */
import type { PermissionLevel } from "./agentPermissions";
import { confirmTool as confirmToolHttp, uploadRequestBody, type WireChat } from "./api";
import { normalizeMode, type SessionMode } from "./sessionModes";
import { withTokenParam } from "./auth";
import type { Attachment, AudioModelsResult } from "./audio";
import {
  normalizeAudioModels,
  normalizeModelInfo,
  normalizeProviderInfo,
  type ModelInfo,
  type ProviderInfo,
} from "./models";
import { readNdjsonStream, type StreamRow } from "./ndjson";

export type Project = {
  id: string;
  name: string;
  root: string;
  created_at: string;
  updated_at: string;
};

export type SessionStatus = "idle" | "running" | "awaiting_approval" | "error";

export { normalizeMode, SESSION_MODES, type SessionMode } from "./sessionModes";

export type SessionSummary = {
  id: string;
  project_id: string | null;
  title: string;
  updated_at: string;
  status: SessionStatus;
  mode: SessionMode;
  last_model: string | null;
  inbox_unread: number;
};

/** One line of ``GET /chats/{id}/events``. Every row carries ``seq`` and
 *  (except ``idle``) ``run_id`` on top of the regular stream-event fields. */
export type RunEvent = StreamRow & { seq?: number; run_id?: string };

export type SessionsEvent =
  | { type: "session_status"; chat_id: string; project_id: string | null; status: SessionStatus }
  | { type: "inbox"; chat_id: string; from_chat_id: string; preview: string }
  | { type: "chat_updated"; chat_id: string; project_id: string | null; title: string }
  | { type: "ping" };

export type { PermissionLevel } from "./agentPermissions";

export type ReasoningOptions = { key: string | null; levels: string[]; default: string | null };
export type CreateChatOptions = { title?: string; mode?: string; model?: string; reasoning_effort?: string };

export type SendMessageBody = {
  permission_level?: PermissionLevel;
  when_busy?: "reject" | "parallel" | "after" | "interrupt";
  text?: string;
  mode?: string;
  model?: string;
  /** Ids from ``uploadAttachment`` (``POST /chats/{id}/attachments``). */
  attachments?: string[];
};
export type SendMessageResult = { run_id: string; chat_id: string; queued?: true };

/** ``content_base64`` is raw base64 or a data URL. */
export type UploadAttachmentBody = { content_base64: string; filename?: string; mime?: string };
export type TranscribeBody = UploadAttachmentBody & { model?: string; language?: string };
export type TranscribeResult = { text: string; model: string; duration_s: number | null };

/** ``409 {error: "busy"}`` from ``POST /chats/{id}/messages``. */
export class BusyError extends Error {
  constructor(message = "This chat is already running.") {
    super(message);
    this.name = "BusyError";
  }
}

/** A non-2xx answer with the server's ``{error, message?}`` body.
 *  ``code`` is ``error`` (e.g. ``"no_audio_model"``); ``message`` prefers
 *  the human ``message`` field. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  constructor(status: number, code: string, message: string) {
    super(message || code || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

/** ``404`` from a chat endpoint: the chat no longer exists (deleted, maybe
 *  from another window — ``DELETE /chats/{id}`` is not broadcast). */
export function isChatNotFound(e: unknown): boolean {
  return e instanceof ApiError && e.status === 404;
}

export function normalizeAttachment(raw: unknown): Attachment | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const id = typeof r.attachment_id === "string" ? r.attachment_id : "";
  if (!id) return null;
  const bytes = Number(r.bytes ?? 0);
  const duration = Number(r.duration_s);
  return {
    attachment_id: id,
    kind: "audio",
    name: typeof r.name === "string" && r.name ? r.name : "recording",
    mime: typeof r.mime === "string" ? r.mime : "",
    bytes: Number.isFinite(bytes) ? bytes : 0,
    duration_s: r.duration_s != null && Number.isFinite(duration) ? duration : null,
  };
}

export interface SessionsApi {
  /** True for the in-memory mock (lets the UI skip backend-only extras). */
  readonly isMock: boolean;
  listProjects(): Promise<Project[]>;
  createProject(root: string | null, name?: string, purpose?: "standalone-chat"): Promise<Project>;
  renameProject(id: string, name: string): Promise<Project>;
  deleteProject(id: string): Promise<void>;
  listProjectChats(projectId: string): Promise<SessionSummary[]>;
  listUnassignedChats(): Promise<SessionSummary[]>;
  createChat(
    projectId: string,
    opts?: CreateChatOptions,
  ): Promise<SessionSummary>;
  loadChat(chatId: string): Promise<WireChat>;
  reasoningOptions(model: string, signal?: AbortSignal): Promise<ReasoningOptions>;
  setReasoningEffort(chatId: string, model: string, effort: string | null): Promise<void>;
  renameChat(chatId: string, title: string): Promise<void>;
  deleteChat(chatId: string): Promise<void>;
  /** Server-side auto-title (old endpoint ``POST /chats/{id}/title``). */
  autoTitle(chatId: string, prompt: string, model?: string): Promise<string>;
  sendMessage(chatId: string, body: SendMessageBody): Promise<SendMessageResult>;
  /** Correct the transcript of a stored voice message
   *  (``PATCH /chats/{id}/messages/{index}``); the recording stays.
   *  Throws ``BusyError`` while a run is active, ``ApiError`` otherwise. */
  setTranscript(
    chatId: string,
    messageIndex: number,
    transcript: string,
    attachmentId?: string | null,
  ): Promise<void>;
  /** Run stored user message ``messageIndex`` again; everything after it
   *  is dropped (``POST /chats/{id}/messages/{index}/rerun``). Throws
   *  ``BusyError`` while a run is active, ``ApiError`` otherwise. */
  rerunMessage(
    chatId: string,
    messageIndex: number,
    opts?: { mode?: string; model?: string; permission_level?: PermissionLevel },
  ): Promise<SendMessageResult>;
  setRunPermissions(chatId: string, runId: string, level: PermissionLevel): Promise<void>;
  cancelRun(chatId: string, runId?: string): Promise<boolean>;
  /** ``remember``: keep the approval (exact command / tool / host); with
   *  ``rememberPattern``, remember that shell pattern instead. */
  confirmTool(
    decisionId: string,
    approved: boolean,
    remember?: boolean,
    rememberPattern?: string | null,
  ): Promise<void>;
  events(chatId: string, after: number, signal: AbortSignal): AsyncIterable<RunEvent>;
  /** Yields one ``ping`` as soon as the stream is open, then server events. */
  sessionsStream(signal: AbortSignal): AsyncIterable<SessionsEvent>;

  /** Save a file into the chat's project for the agent to read (legacy
   *  ``POST /chat/upload`` + ``chat_id``); returns the path relative to the
   *  project root. The chat must exist. */
  uploadFile(chatId: string, filename: string, contentBase64: string, subdir?: string): Promise<string>;

  // ── audio + model catalog (docs/api-sessions-v2.md → Attachments and audio)
  /** Store a recording for the chat's next message. Throws ``ApiError``. */
  uploadAttachment(chatId: string, body: UploadAttachmentBody): Promise<Attachment>;
  /** What an ``<audio src>`` plays: the original upload, or with ``wav``
   *  the 16 kHz WAV copy (for formats the browser can't decode, e.g.
   *  AIFF in Chrome). Both honour Range. */
  attachmentUrl(chatId: string, attachmentId: string, opts?: { wav?: boolean }): string;
  fetchWorkspaceImage(chatId: string, path: string, signal: AbortSignal): Promise<Blob>;
  fetchAttachment(chatId: string, attachmentId: string, signal: AbortSignal): Promise<Blob>;
  /** Dictation. Throws ``ApiError`` (``503 no_audio_model``, ``400 model_cannot_listen``, ``502``). */
  transcribe(body: TranscribeBody): Promise<TranscribeResult>;
  /** Who can listen; ``model`` narrows it to one model (key or name). */
  audioModels(model?: string): Promise<AudioModelsResult>;
  /** Configured model profiles with provider + locality (``GET /models``). */
  listModels(): Promise<ModelInfo[]>;
  startLocalModel(model: string): Promise<void>;
  stopLocalModel(model: string): Promise<void>;
  /** Configured providers; ``health`` also probes each one (slower). */
  listProviders(health?: boolean): Promise<ProviderInfo[]>;
}

// ── Normalisation ────────────────────────────────────────────────────

function str(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

const STATUSES: readonly SessionStatus[] = ["idle", "running", "awaiting_approval", "error"];

export function normalizeStatus(value: unknown): SessionStatus {
  return STATUSES.includes(value as SessionStatus) ? (value as SessionStatus) : "idle";
}

function withCanonicalMode<T extends { mode?: string }>(body: T): T {
  return body.mode === undefined ? body : { ...body, mode: normalizeMode(body.mode) };
}

/** Accepts both the v2 ``ChatSummary`` and the legacy ``GET /chats`` item
 *  (``{id, title, message_count, workspace}``) and fills safe defaults. */
export function normalizeSummary(raw: unknown): SessionSummary | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const id = str(r.id);
  if (!id) return null;
  const unread = Number(r.inbox_unread ?? 0);
  return {
    id,
    project_id: typeof r.project_id === "string" && r.project_id ? r.project_id : null,
    title: str(r.title),
    updated_at: str(r.updated_at),
    status: normalizeStatus(r.status),
    mode: normalizeMode(r.mode),
    last_model: typeof r.last_model === "string" && r.last_model ? r.last_model : null,
    inbox_unread: Number.isFinite(unread) && unread > 0 ? Math.floor(unread) : 0,
  };
}

export function normalizeProject(raw: unknown): Project | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const id = str(r.id);
  if (!id) return null;
  const root = str(r.root);
  return {
    id,
    root,
    name: str(r.name) || basename(root) || id,
    created_at: str(r.created_at),
    updated_at: str(r.updated_at),
  };
}

export function basename(path: string): string {
  const trimmed = path.replace(/[\\/]+$/, "");
  const idx = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  return idx >= 0 ? trimmed.slice(idx + 1) : trimmed;
}

/** Parse one ``/sessions/stream`` row; unknown or malformed rows → null. */
export function parseSessionsEvent(row: StreamRow): SessionsEvent | null {
  const chatId = str(row.chat_id);
  switch (row.type) {
    case "session_status":
      if (!chatId) return null;
      return {
        type: "session_status",
        chat_id: chatId,
        project_id: str(row.project_id) || null,
        status: normalizeStatus(row.status),
      };
    case "inbox":
      if (!chatId) return null;
      return {
        type: "inbox",
        chat_id: chatId,
        from_chat_id: str(row.from_chat_id),
        preview: str(row.preview),
      };
    case "chat_updated":
      if (!chatId) return null;
      return {
        type: "chat_updated",
        chat_id: chatId,
        project_id: str(row.project_id) || null,
        title: str(row.title),
      };
    case "ping":
      return { type: "ping" };
    default:
      return null;
  }
}

// ── HTTP implementation ──────────────────────────────────────────────

async function errorText(r: Response): Promise<string> {
  const text = await r.text().catch(() => "");
  if (!text) return `HTTP ${r.status}`;
  try {
    const j = JSON.parse(text) as { error?: unknown };
    if (typeof j.error === "string" && j.error) return j.error;
  } catch {
    // not JSON
  }
  return text;
}

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error(await errorText(r));
  return (await r.json()) as T;
}

/** Like ``json`` but failures keep the status and error code. */
async function jsonOrApiError<T>(r: Response): Promise<T> {
  if (r.ok) return (await r.json()) as T;
  throw await apiErrorOf(r);
}

async function apiErrorOf(r: Response): Promise<ApiError> {
  const text = await r.text().catch(() => "");
  let code = "";
  let message = "";
  try {
    const j = JSON.parse(text) as { error?: unknown; message?: unknown };
    code = typeof j.error === "string" ? j.error : "";
    message = typeof j.message === "string" ? j.message : "";
  } catch {
    message = text;
  }
  return new ApiError(r.status, code, message || code || `HTTP ${r.status}`);
}

const JSON_HEADERS = { "Content-Type": "application/json" };

export function createHttpSessionsApi(base: string): SessionsApi {
  const b = base.trim().replace(/\/$/, "");
  const enc = encodeURIComponent;
  const attachmentPath = (chatId: string, attachmentId: string) =>
    `${b}/chats/${enc(chatId)}/attachments/${enc(attachmentId)}`;
  const savingReasoning = new Map<string, Promise<void>>();

  const summaries = (raw: unknown): SessionSummary[] => {
    const list = (raw as { chats?: unknown[] } | null)?.chats ?? [];
    return list.map(normalizeSummary).filter((s): s is SessionSummary => s !== null);
  };

  return {
    isMock: false,
    async listProjects() {
      const j = await json<{ projects?: unknown[] }>(await fetch(`${b}/projects`));
      return (j.projects ?? [])
        .map(normalizeProject)
        .filter((p): p is Project => p !== null);
    },
    async createProject(root, name, purpose) {
      const body: Record<string, string | boolean> = root !== null ? { root } : purpose === "standalone-chat" ? { new_workspace: true } : {};
      if (name && name.trim()) body.name = name.trim();
      const r = await fetch(`${b}/projects`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(body),
      });
      const p = normalizeProject(await json<unknown>(r));
      if (!p) throw new Error("Malformed project response");
      return p;
    },
    async renameProject(id, name) {
      const r = await fetch(`${b}/projects/${enc(id)}`, {
        method: "PATCH",
        headers: JSON_HEADERS,
        body: JSON.stringify({ name }),
      });
      const p = normalizeProject(await json<unknown>(r));
      if (!p) throw new Error("Malformed project response");
      return p;
    },
    async deleteProject(id) {
      const r = await fetch(`${b}/projects/${enc(id)}`, { method: "DELETE" });
      if (!r.ok && r.status !== 404) throw new Error(await errorText(r));
    },
    async listProjectChats(projectId) {
      return summaries(await json<unknown>(await fetch(`${b}/projects/${enc(projectId)}/chats`)));
    },
    async listUnassignedChats() {
      return summaries(await json<unknown>(await fetch(`${b}/chats?project_id=none`)));
    },
    async createChat(projectId, opts = {}) {
      const r = await fetch(`${b}/projects/${enc(projectId)}/chats`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(withCanonicalMode(opts)),
      });
      const s = normalizeSummary(await json<unknown>(r));
      if (!s) throw new Error("Malformed chat response");
      return s;
    },
    async loadChat(chatId) {
      // ApiError keeps the status: a 404 means the chat was deleted elsewhere.
      const j = await jsonOrApiError<{ chat: WireChat }>(await fetch(`${b}/chats/${enc(chatId)}`));
      return j.chat;
    },
    async reasoningOptions(model, signal) {
      return jsonOrApiError<ReasoningOptions>(await fetch(`${b}/models/reasoning?model=${enc(model)}`, { signal }));
    },
    async setReasoningEffort(chatId, model, effort) {
      const previous = savingReasoning.get(chatId);
      const save = (async () => {
        await previous?.catch(() => undefined);
        const response = await fetch(`${b}/chats/${enc(chatId)}/reasoning`, {
          method: "PATCH",
          headers: JSON_HEADERS,
          body: JSON.stringify({ model, reasoning_effort: effort }),
        });
        await jsonOrApiError<unknown>(response);
      })();
      savingReasoning.set(chatId, save);
      try {
        await save;
      } finally {
        if (savingReasoning.get(chatId) === save) savingReasoning.delete(chatId);
      }
    },
    async renameChat(chatId, title) {
      const r = await fetch(`${b}/chats/${enc(chatId)}`, {
        method: "PATCH",
        headers: JSON_HEADERS,
        body: JSON.stringify({ title }),
      });
      if (!r.ok) throw new Error(await errorText(r));
    },
    async deleteChat(chatId) {
      const r = await fetch(`${b}/chats/${enc(chatId)}`, { method: "DELETE" });
      if (!r.ok && r.status !== 404) throw new Error(await errorText(r));
    },
    async autoTitle(chatId, prompt, model) {
      const body: Record<string, string> = { prompt };
      if (model) body.model = model;
      const r = await fetch(`${b}/chats/${enc(chatId)}/title`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(body),
      });
      return (await json<{ title?: string }>(r)).title ?? "";
    },
    async sendMessage(chatId, message) {
      await savingReasoning.get(chatId);
      const body = withCanonicalMode(message);
      const r = await fetch(`${b}/chats/${enc(chatId)}/messages`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(body),
      });
      if (r.status === 409) throw new BusyError();
      return json<SendMessageResult>(r);
    },
    async setTranscript(chatId, messageIndex, transcript, attachmentId) {
      const body: Record<string, string> = { transcript };
      if (attachmentId) body.attachment_id = attachmentId;
      const r = await fetch(`${b}/chats/${enc(chatId)}/messages/${messageIndex}`, {
        method: "PATCH",
        headers: JSON_HEADERS,
        body: JSON.stringify(body),
      });
      if (r.status === 409) throw new BusyError();
      await jsonOrApiError<unknown>(r);
    },
    async rerunMessage(chatId, messageIndex, opts = {}) {
      await savingReasoning.get(chatId);
      const body: Record<string, string> = {};
      if (opts.mode !== undefined) body.mode = normalizeMode(opts.mode);
      if (opts.model) body.model = opts.model;
      if (opts.permission_level) body.permission_level = opts.permission_level;
      const r = await fetch(`${b}/chats/${enc(chatId)}/messages/${messageIndex}/rerun`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(body),
      });
      if (r.status === 409) throw new BusyError();
      return jsonOrApiError<SendMessageResult>(r);
    },
    async setRunPermissions(chatId, runId, level) {
      await jsonOrApiError(await fetch(`${b}/chats/${enc(chatId)}/runs/${enc(runId)}/permissions`, {
        method: "PATCH", headers: JSON_HEADERS, body: JSON.stringify({ permission_level: level }),
      }));
    },
    async cancelRun(chatId, runId) {
      const r = await fetch(`${b}/chats/${enc(chatId)}/cancel`, {
        method: "POST",
        ...(runId ? { headers: JSON_HEADERS, body: JSON.stringify({ run_id: runId }) } : {}),
      });
      return (await json<{ cancelled?: boolean }>(r)).cancelled === true;
    },
    confirmTool(decisionId, approved, remember = false, rememberPattern = null) {
      return confirmToolHttp(b, decisionId, approved, remember, rememberPattern);
    },
    async *events(chatId, after, signal) {
      const r = await fetch(`${b}/chats/${enc(chatId)}/events?after=${Math.max(0, after)}`, {
        signal,
      });
      if (!r.ok) throw await apiErrorOf(r);
      for await (const row of readNdjsonStream(r.body)) {
        yield row as RunEvent;
      }
    },
    async *sessionsStream(signal) {
      const r = await fetch(`${b}/sessions/stream`, { signal });
      if (!r.ok) throw new Error(await errorText(r));
      // Synthetic ping as soon as the stream is open (the server's first
      // real ping can be up to 15 s away) so callers know they're live.
      yield { type: "ping" };
      for await (const row of readNdjsonStream(r.body)) {
        const ev = parseSessionsEvent(row);
        if (ev) yield ev;
      }
    },
    async uploadFile(chatId, filename, contentBase64, subdir) {
      const body = uploadRequestBody(filename, contentBase64, chatId);
      const r = await fetch(`${b}/chat/upload`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(subdir ? { ...body, subdir } : body),
      });
      return (await json<{ saved: string }>(r)).saved;
    },
    async uploadAttachment(chatId, body) {
      const r = await fetch(`${b}/chats/${enc(chatId)}/attachments`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(body),
      });
      const att = normalizeAttachment(await jsonOrApiError<unknown>(r));
      if (!att) throw new Error("Malformed attachment response");
      return att;
    },
    attachmentUrl(chatId, attachmentId, opts = {}) {
      const url = attachmentPath(chatId, attachmentId);
      // <audio src> cannot send the Authorization header.
      return withTokenParam(opts.wav ? `${url}?format=wav` : url);
    },
    async fetchWorkspaceImage(chatId, path, signal) {
      const query = new URLSearchParams({ path });
      const response = await fetch(`${b}/chats/${enc(chatId)}/workspace-image?${query}`, {
        method: "GET",
        signal,
        redirect: "error",
      });
      if (!response.ok) throw await apiErrorOf(response);
      return response.blob();
    },
    async fetchAttachment(chatId, attachmentId, signal) {
      const response = await fetch(attachmentPath(chatId, attachmentId), {
        signal,
        redirect: "error",
      });
      if (!response.ok) throw await apiErrorOf(response);
      return response.blob();
    },
    async transcribe(body) {
      const r = await fetch(`${b}/audio/transcribe`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify(body),
      });
      const j = await jsonOrApiError<{ text?: unknown; model?: unknown; duration_s?: unknown }>(r);
      const duration = Number(j.duration_s);
      return {
        text: typeof j.text === "string" ? j.text : "",
        model: typeof j.model === "string" ? j.model : "",
        duration_s: Number.isFinite(duration) ? duration : null,
      };
    },
    async audioModels(model) {
      const q = model ? `?model=${enc(model)}` : "";
      return normalizeAudioModels(await jsonOrApiError<unknown>(await fetch(`${b}/audio/models${q}`)));
    },
    async listModels() {
      const j = await jsonOrApiError<{ models?: unknown[] }>(await fetch(`${b}/models`));
      return (j.models ?? []).map(normalizeModelInfo).filter((m): m is ModelInfo => m !== null);
    },
    async startLocalModel(model) {
      const response = await fetch(`${b}/inference/start`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify({ model }),
      });
      const result = await jsonOrApiError<{ started: boolean; error?: string }>(response);
      if (!result.started) throw new Error(result.error || "Model failed to start.");
    },
    async stopLocalModel(model) {
      const response = await fetch(`${b}/inference/stop`, {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify({ model }),
      });
      const result = await jsonOrApiError<{ stopped: boolean; error?: string }>(response);
      if (!result.stopped) throw new Error(result.error || `Model ${model} was not stopped.`);
    },
    async listProviders(health = false) {
      const j = await jsonOrApiError<{ providers?: unknown[] }>(
        await fetch(`${b}/providers${health ? "?health=1" : ""}`),
      );
      return (j.providers ?? [])
        .map(normalizeProviderInfo)
        .filter((p): p is ProviderInfo => p !== null);
    },
  };
}
