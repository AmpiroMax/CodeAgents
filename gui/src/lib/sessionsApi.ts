import { createJsonClient, deleteResource, jsonRequest, type ResponseError } from "./jsonRequest";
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
  /** Omit the project for every chat, or pass null for unassigned chats. */
  listChats(projectId?: string | null): Promise<SessionSummary[]>;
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

const sessionError: ResponseError = async (response) => new Error(await errorText(response));
const busyError = (errorOf: ResponseError): ResponseError =>
  (response) => response.status === 409 ? Promise.resolve(new BusyError()) : errorOf(response);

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

const request = createJsonClient(sessionError);
const requestTyped = createJsonClient(apiErrorOf);
const requestSend = createJsonClient(busyError(sessionError));
const requestEdit = createJsonClient(busyError(apiErrorOf));

export function createHttpSessionsApi(base: string): SessionsApi {
  const b = base.trim().replace(/\/$/, "");
  const enc = encodeURIComponent;
  const projectPath = (id: string) => `${b}/projects/${enc(id)}`;
  const chatPath = (id: string) => `${b}/chats/${enc(id)}`;
  const attachmentPath = (chatId: string, attachmentId: string) =>
    `${chatPath(chatId)}/attachments/${enc(attachmentId)}`;
  const fetchBlob = async (url: string, init: RequestInit) => {
    const response = await fetch(url, { ...init, redirect: "error" });
    if (!response.ok) throw await apiErrorOf(response);
    return response.blob();
  };
  const savingReasoning = new Map<string, Promise<void>>();

  const writeProject = async (url: string, method: "POST" | "PATCH", body: unknown): Promise<Project> => {
    const project = normalizeProject(await request<unknown>(url, jsonRequest(method, body)));
    if (!project) throw new Error("Malformed project response");
    return project;
  };

  const summaries = (raw: unknown): SessionSummary[] => {
    const list = (raw as { chats?: unknown[] } | null)?.chats ?? [];
    return list.map(normalizeSummary).filter((s): s is SessionSummary => s !== null);
  };

  return {
    isMock: false,
    async listProjects() {
      const j = await request<{ projects?: unknown[] }>(`${b}/projects`);
      return (j.projects ?? [])
        .map(normalizeProject)
        .filter((p): p is Project => p !== null);
    },
    async createProject(root, name, purpose) {
      const body: Record<string, string | boolean> = root !== null ? { root } : purpose === "standalone-chat" ? { new_workspace: true } : {};
      if (name && name.trim()) body.name = name.trim();
      return writeProject(`${b}/projects`, "POST", body);
    },
    async renameProject(id, name) {
      return writeProject(projectPath(id), "PATCH", { name });
    },
    async deleteProject(id) {
      return deleteResource(projectPath(id), sessionError);
    },
    async listChats(projectId) {
      if (projectId != null) return summaries(await request(`${projectPath(projectId)}/chats`));
      const filter = projectId === null ? "&project_id=none" : "";
      return summaries(await request(`${b}/chats?view=summary${filter}`));
    },
    async createChat(projectId, opts = {}) {
      const body = withCanonicalMode(opts);
      const s = normalizeSummary(await request<unknown>(`${projectPath(projectId)}/chats`, jsonRequest("POST", body)));
      if (!s) throw new Error("Malformed chat response");
      return s;
    },
    async loadChat(chatId) {
      // ApiError keeps the status: a 404 means the chat was deleted elsewhere.
      const j = await requestTyped<{ chat: WireChat }>(chatPath(chatId));
      return j.chat;
    },
    async reasoningOptions(model, signal) {
      return requestTyped<ReasoningOptions>(`${b}/models/reasoning?model=${enc(model)}`, { signal });
    },
    async setReasoningEffort(chatId, model, effort) {
      const previous = savingReasoning.get(chatId);
      const save = (async () => {
        await previous?.catch(() => undefined);
        await requestTyped(`${chatPath(chatId)}/reasoning`, jsonRequest("PATCH", { model, reasoning_effort: effort }));
      })();
      savingReasoning.set(chatId, save);
      try {
        await save;
      } finally {
        if (savingReasoning.get(chatId) === save) savingReasoning.delete(chatId);
      }
    },
    async renameChat(chatId, title) {
      const r = await fetch(chatPath(chatId), jsonRequest("PATCH", { title }));
      if (!r.ok) throw new Error(await errorText(r));
    },
    async deleteChat(chatId) {
      return deleteResource(chatPath(chatId), sessionError);
    },
    async autoTitle(chatId, prompt, model) {
      const body: Record<string, string> = { prompt };
      if (model) body.model = model;
      return (await request<{ title?: string }>(`${chatPath(chatId)}/title`, jsonRequest("POST", body))).title ?? "";
    },
    async sendMessage(chatId, message) {
      await savingReasoning.get(chatId);
      const body = withCanonicalMode(message);
      return requestSend<SendMessageResult>(`${chatPath(chatId)}/messages`, jsonRequest("POST", body));
    },
    async setTranscript(chatId, messageIndex, transcript, attachmentId) {
      const body: Record<string, string> = { transcript };
      if (attachmentId) body.attachment_id = attachmentId;
      await requestEdit<unknown>(`${chatPath(chatId)}/messages/${messageIndex}`, jsonRequest("PATCH", body));
    },
    async rerunMessage(chatId, messageIndex, opts = {}) {
      await savingReasoning.get(chatId);
      const body: Record<string, string> = {};
      if (opts.mode !== undefined) body.mode = normalizeMode(opts.mode);
      if (opts.model) body.model = opts.model;
      if (opts.permission_level) body.permission_level = opts.permission_level;
      return requestEdit<SendMessageResult>(`${chatPath(chatId)}/messages/${messageIndex}/rerun`, jsonRequest("POST", body));
    },
    async setRunPermissions(chatId, runId, level) {
      await requestTyped(`${chatPath(chatId)}/runs/${enc(runId)}/permissions`, jsonRequest("PATCH", { permission_level: level }));
    },
    async cancelRun(chatId, runId) {
      const init = runId ? jsonRequest("POST", { run_id: runId }) : { method: "POST" };
      const result = await request<{ cancelled?: boolean }>(`${chatPath(chatId)}/cancel`, init);
      return result.cancelled === true;
    },
    confirmTool(decisionId, approved, remember = false, rememberPattern = null) {
      return confirmToolHttp(b, decisionId, approved, remember, rememberPattern);
    },
    async *events(chatId, after, signal) {
      const r = await fetch(`${chatPath(chatId)}/events?after=${Math.max(0, after)}`, {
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
      return (await request<{ saved: string }>(`${b}/chat/upload`, jsonRequest("POST", subdir ? { ...body, subdir } : body))).saved;
    },
    async uploadAttachment(chatId, body) {
      const att = normalizeAttachment(await requestTyped<unknown>(`${chatPath(chatId)}/attachments`, jsonRequest("POST", body)));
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
      return fetchBlob(`${chatPath(chatId)}/workspace-image?${query}`, { method: "GET", signal });
    },
    async fetchAttachment(chatId, attachmentId, signal) {
      return fetchBlob(attachmentPath(chatId, attachmentId), { signal });
    },
    async transcribe(body) {
      const j = await requestTyped<{ text?: unknown; model?: unknown; duration_s?: unknown }>(`${b}/audio/transcribe`, jsonRequest("POST", body));
      const duration = Number(j.duration_s);
      return {
        text: typeof j.text === "string" ? j.text : "",
        model: typeof j.model === "string" ? j.model : "",
        duration_s: Number.isFinite(duration) ? duration : null,
      };
    },
    async audioModels(model) {
      const q = model ? `?model=${enc(model)}` : "";
      return normalizeAudioModels(await requestTyped<unknown>(`${b}/audio/models${q}`));
    },
    async listModels() {
      const j = await requestTyped<{ models?: unknown[] }>(`${b}/models`);
      return (j.models ?? []).map(normalizeModelInfo).filter((m): m is ModelInfo => m !== null);
    },
    async startLocalModel(model) {
      const result = await requestTyped<{ started: boolean; error?: string }>(`${b}/inference/start`, jsonRequest("POST", { model }));
      if (!result.started) throw new Error(result.error || "Model failed to start.");
    },
    async stopLocalModel(model) {
      const result = await requestTyped<{ stopped: boolean; error?: string }>(`${b}/inference/stop`, jsonRequest("POST", { model }));
      if (!result.stopped) throw new Error(result.error || `Model ${model} was not stopped.`);
    },
    async listProviders(health = false) {
      const j = await requestTyped<{ providers?: unknown[] }>(`${b}/providers${health ? "?health=1" : ""}`);
      return (j.providers ?? [])
        .map(normalizeProviderInfo)
        .filter((p): p is ProviderInfo => p !== null);
    },
  };
}
