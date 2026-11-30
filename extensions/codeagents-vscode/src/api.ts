/**
 * Typed client for the CodeAgents backend (Sessions API v2, see
 * docs/api-sessions-v2.md). No vscode imports: runs under plain node too.
 */
import { authHeaders, readApiToken } from "./auth";
import {
    ApiError, joinUrl, networkError, openHttp, parseResponse, readResponse, requestJson, responseError,
} from "./httpTransport";
import { NdjsonReader, NdjsonParseError } from "./ndjson";

export { ApiError, joinUrl } from "./httpTransport";

// ── Data shapes (contract) ──────────────────────────────────────────────

export type SessionStatus = "idle" | "running" | "awaiting_approval" | "error";
export const CHAT_MODES = ["ask", "agent", "plan"] as const;
export type ChatMode = (typeof CHAT_MODES)[number];
export const MODE_LABELS: Record<ChatMode, string> = { ask: "Ask", agent: "Agent", plan: "Plan" };
const SESSION_STATUSES: readonly SessionStatus[] = ["idle", "running", "awaiting_approval", "error"];

export interface Project {
    id: string;
    name: string;
    root: string;
    created_at: string;
    updated_at: string;
}

export interface ChatSummary {
    id: string;
    project_id: string | null;
    title: string;
    updated_at: string;
    status: SessionStatus;
    mode: ChatMode;
    last_model: string | null;
    inbox_unread: number;
}

export type SessionStreamEvent =
    | { type: "session_status"; chat_id: string; project_id: string | null; status: SessionStatus }
    | { type: "inbox"; chat_id: string; from_chat_id: string | null; preview: string }
    | { type: "chat_updated"; chat_id: string; project_id: string | null; title: string | null }
    | { type: "ping" };

export interface ChatContentRecord {
    type: string;
    text?: string;
}

export interface ChatMessageRecord {
    role: string;
    content: ChatContentRecord[];
}

/** Stored chat (`GET /chats/{id}` → `{chat}`); only the fields we read. */
export interface ChatRecord {
    id: string;
    messages: ChatMessageRecord[];
    meta: Record<string, unknown>;
}

export interface RunStarted {
    run_id: string;
    chat_id: string;
}

// ── Normalisation (defensive: the backend evolves in parallel) ──────────

function isObject(v: unknown): v is Record<string, unknown> {
    return typeof v === "object" && v !== null && !Array.isArray(v);
}

function str(v: unknown, fallback = ""): string {
    return typeof v === "string" ? v : fallback;
}

function optStr(v: unknown): string | null {
    return typeof v === "string" && v !== "" ? v : null;
}

export function normalizeStatus(v: unknown): SessionStatus {
    return SESSION_STATUSES.includes(v as SessionStatus) ? (v as SessionStatus) : "idle";
}

export function normalizeMode(v: unknown): ChatMode {
    const mode = typeof v === "string" ? v.trim().toLowerCase() : v;
    if (mode === "ask" || mode === "quick" || mode === "research") return "ask";
    return mode === "plan" ? "plan" : "agent";
}

export function normalizeProject(raw: unknown): Project | undefined {
    if (!isObject(raw) || typeof raw.id !== "string" || typeof raw.root !== "string") {
        return undefined;
    }
    const root = raw.root;
    const base = root.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || root;
    return {
        id: raw.id,
        name: str(raw.name) || base,
        root,
        created_at: str(raw.created_at),
        updated_at: str(raw.updated_at),
    };
}

export function normalizeChatSummary(raw: unknown): ChatSummary | undefined {
    if (!isObject(raw) || typeof raw.id !== "string" || raw.id === "") {
        return undefined;
    }
    const unread = Number(raw.inbox_unread);
    return {
        id: raw.id,
        project_id: optStr(raw.project_id),
        title: str(raw.title) || "Untitled session",
        updated_at: str(raw.updated_at),
        status: normalizeStatus(raw.status),
        mode: normalizeMode(raw.mode),
        last_model: optStr(raw.last_model),
        inbox_unread: Number.isFinite(unread) && unread > 0 ? Math.floor(unread) : 0,
    };
}

export function normalizeChatRecord(raw: unknown): ChatRecord | undefined {
    if (!isObject(raw) || typeof raw.id !== "string") {
        return undefined;
    }
    const messages: ChatMessageRecord[] = [];
    if (Array.isArray(raw.messages)) {
        for (const m of raw.messages) {
            if (!isObject(m) || typeof m.role !== "string") {
                continue;
            }
            const content: ChatContentRecord[] = [];
            if (Array.isArray(m.content)) {
                for (const c of m.content) {
                    if (isObject(c) && typeof c.type === "string") {
                        content.push(
                            typeof c.text === "string" ? { type: c.type, text: c.text } : { type: c.type }
                        );
                    }
                }
            } else if (typeof m.content === "string") {
                content.push({ type: "text", text: m.content });
            }
            messages.push({ role: m.role, content });
        }
    }
    const meta = isObject(raw.meta) ? { ...raw.meta } : {};
    if ("mode" in meta) meta.mode = normalizeMode(meta.mode);
    return { id: raw.id, messages, meta };
}

export function parseSessionEvent(raw: unknown): SessionStreamEvent | undefined {
    if (!isObject(raw) || typeof raw.type !== "string") {
        return undefined;
    }
    switch (raw.type) {
        case "ping":
            return { type: "ping" };
        case "session_status":
            if (typeof raw.chat_id !== "string") {
                return undefined;
            }
            return {
                type: "session_status",
                chat_id: raw.chat_id,
                project_id: optStr(raw.project_id),
                status: normalizeStatus(raw.status),
            };
        case "inbox":
            if (typeof raw.chat_id !== "string") {
                return undefined;
            }
            return {
                type: "inbox",
                chat_id: raw.chat_id,
                from_chat_id: optStr(raw.from_chat_id),
                preview: str(raw.preview),
            };
        case "chat_updated":
            if (typeof raw.chat_id !== "string") {
                return undefined;
            }
            return {
                type: "chat_updated",
                chat_id: raw.chat_id,
                project_id: optStr(raw.project_id),
                title: typeof raw.title === "string" ? raw.title : null,
            };
        default:
            return undefined;
    }
}

// ── HTTP plumbing ───────────────────────────────────────────────────────

export interface StreamHandlers<T> {
    onEvent(event: T): void;
    /** Response headers received with HTTP 200. */
    onOpen?(): void;
    onBadLine?(err: NdjsonParseError): void;
}

export type StreamEnd =
    | { reason: "end" }
    | { reason: "closed" }
    | { reason: "error"; error: Error };

export interface StreamHandle {
    close(): void;
    readonly ended: Promise<StreamEnd>;
}

export class CodeAgentsClient {
    constructor(
        private readonly getBaseUrl: () => string,
        private readonly defaultTimeoutMs = 15_000,
        /** API token for every request (`~/.codeagents/api_token`, see auth.ts). */
        private readonly getToken: () => string | undefined = () => readApiToken()
    ) {}

    get baseUrl(): string {
        return this.getBaseUrl().trim().replace(/\/+$/, "");
    }

    url(apiPath: string): URL {
        return joinUrl(this.baseUrl, apiPath);
    }

    // ── endpoints ──

    async health(timeoutMs = 3_000): Promise<{ ok: boolean; version?: string }> {
        const body = await this.requestJson<unknown>("GET", "/health", undefined, timeoutMs);
        if (isObject(body)) {
            return {
                ok: body.ok !== false,
                ...(typeof body.version === "string" ? { version: body.version } : {}),
            };
        }
        return { ok: true };
    }

    async listProjects(): Promise<Project[]> {
        const body = await this.requestJson<unknown>("GET", "/projects");
        const list = isObject(body) && Array.isArray(body.projects) ? body.projects : [];
        return list.map(normalizeProject).filter((p): p is Project => !!p);
    }

    /** `POST /projects {root}` — idempotent per resolved root. */
    async ensureProject(root: string, name?: string): Promise<Project> {
        const body = await this.requestJson<unknown>("POST", "/projects", name ? { root, name } : { root });
        const project = normalizeProject(isObject(body) && isObject(body.project) ? body.project : body);
        if (!project) {
            throw new ApiError("Unexpected response from POST /projects", 200, body);
        }
        return project;
    }

    async listProjectChats(projectId: string): Promise<ChatSummary[]> {
        const body = await this.requestJson<unknown>("GET", `/projects/${enc(projectId)}/chats`);
        const list = isObject(body) && Array.isArray(body.chats) ? body.chats : [];
        return list
            .map(normalizeChatSummary)
            .filter((c): c is ChatSummary => !!c)
            .map((c) => (c.project_id ? c : { ...c, project_id: projectId }));
    }

    async createChat(
        projectId: string,
        opts: { title?: string; mode?: ChatMode; model?: string } = {}
    ): Promise<ChatSummary> {
        const payload: Record<string, string> = {};
        if (opts.title) {
            payload.title = opts.title;
        }
        if (opts.mode !== undefined) {
            payload.mode = opts.mode;
        }
        if (opts.model) {
            payload.model = opts.model;
        }
        const body = await this.requestJson<unknown>("POST", `/projects/${enc(projectId)}/chats`, payload);
        const chat = normalizeChatSummary(isObject(body) && isObject(body.chat) ? body.chat : body);
        if (!chat) {
            throw new ApiError("Unexpected response from POST /projects/{id}/chats", 200, body);
        }
        return chat.project_id ? chat : { ...chat, project_id: projectId };
    }

    async getChat(chatId: string): Promise<ChatRecord> {
        const body = await this.requestJson<unknown>("GET", `/chats/${enc(chatId)}`);
        const chat = normalizeChatRecord(isObject(body) && isObject(body.chat) ? body.chat : body);
        if (!chat) {
            throw new ApiError("Unexpected response from GET /chats/{id}", 200, body);
        }
        return chat;
    }

    /** Legacy endpoint (`PATCH /chats/{id}` with `{title}`), still served by v2. */
    async renameChat(chatId: string, title: string): Promise<void> {
        await this.requestJson<unknown>("PATCH", `/chats/${enc(chatId)}`, { title });
    }

    async deleteChat(chatId: string): Promise<void> {
        await this.requestJson<unknown>("DELETE", `/chats/${enc(chatId)}`);
    }

    /** `POST /chats/{id}/messages` → 202. Throws ApiError with `isBusy` on 409. */
    async sendMessage(
        chatId: string,
        msg: { text: string; mode?: ChatMode; model?: string }
    ): Promise<RunStarted> {
        const body = await this.requestJson<unknown>("POST", `/chats/${enc(chatId)}/messages`, msg);
        return {
            run_id: isObject(body) ? str(body.run_id) : "",
            chat_id: isObject(body) ? str(body.chat_id, chatId) : chatId,
        };
    }

    async cancelRun(chatId: string): Promise<boolean> {
        const body = await this.requestJson<unknown>("POST", `/chats/${enc(chatId)}/cancel`, {});
        return isObject(body) ? body.cancelled === true : false;
    }

    /** `GET /sessions/stream` — global NDJSON status feed for sidebars. */
    openSessionsStream(handlers: StreamHandlers<SessionStreamEvent>): StreamHandle {
        return this.openNdjson("/sessions/stream", {
            onEvent: (raw) => {
                const ev = parseSessionEvent(raw);
                if (ev) {
                    handlers.onEvent(ev);
                }
            },
            ...(handlers.onOpen ? { onOpen: handlers.onOpen } : {}),
            ...(handlers.onBadLine ? { onBadLine: handlers.onBadLine } : {}),
        });
    }

    // ── plumbing ──

    async requestJson<T>(
        method: string,
        apiPath: string,
        payload?: unknown,
        timeoutMs = this.defaultTimeoutMs
    ): Promise<T> {
        const { body } = await requestJson(this.url(apiPath), {
            method,
            headers: authHeaders(this.getToken()),
            payload,
            timeoutMs,
        }, "CodeAgents");
        return body as T;
    }

    openNdjson(apiPath: string, handlers: StreamHandlers<unknown>): StreamHandle {
        const url = this.url(apiPath);
        let resolveEnded!: (end: StreamEnd) => void;
        const ended = new Promise<StreamEnd>((r) => (resolveEnded = r));
        let settled = false;
        let closedByUs = false;
        const finish = (end: StreamEnd): void => {
            if (!settled) {
                settled = true;
                resolveEnded(end);
            }
        };
        const onResponseError = (error: Error) =>
            finish(closedByUs ? { reason: "closed" } : { reason: "error", error });
        const req = openHttp(
            url,
            { method: "GET", accept: "application/x-ndjson", headers: authHeaders(this.getToken()) },
            (res) => {
                const status = res.statusCode ?? 0;
                if (status !== 200) {
                    readResponse(res, (status, text) => finish({
                        reason: "error",
                        error: responseError("GET", url, status, parseResponse(text, true), "CodeAgents", "error"),
                    }), onResponseError);
                    return;
                }
                handlers.onOpen?.();
                const reader = new NdjsonReader(handlers.onBadLine);
                const emit = (values: unknown[]): void => {
                    for (const v of values) {
                        try {
                            handlers.onEvent(v);
                        } catch {
                            /* a handler bug must not kill the stream */
                        }
                    }
                };
                res.on("data", (chunk: Buffer) => emit(reader.push(chunk)));
                res.on("end", () => {
                    emit(reader.flush());
                    finish({ reason: "end" });
                });
                res.on("error", onResponseError);
                res.on("close", () => finish(closedByUs ? { reason: "closed" } : { reason: "end" }));
            },
            (err) => finish(closedByUs ? { reason: "closed" } : {
                reason: "error",
                error: networkError(err, url, "CodeAgents"),
            })
        );
        return {
            ended,
            close: () => {
                closedByUs = true;
                req.destroy();
                finish({ reason: "closed" });
            },
        };
    }
}

function enc(id: string): string {
    return encodeURIComponent(id);
}
