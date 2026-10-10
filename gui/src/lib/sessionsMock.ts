/**
 * In-memory implementation of ``SessionsApi`` (docs/api-sessions-v2.md).
 *
 * Two uses:
 * - tests drive it manually (``startRun`` / ``emit`` / ``endRun`` /
 *   ``dropStreams``) to exercise seq replay and reconnect bookkeeping;
 * - ``npm run dev`` with ``?mock=1`` (or ``VITE_MOCK=1``) runs scripted fake
 *   agent runs so the UI can be developed without the Python backend.
 */
import type { WireChat, WireContent, WireMessage } from "./api";
import { baseMime, splitDataUrl, type Attachment, type AudioModelRow, type AudioModelsResult } from "./audio";
import type { ModelInfo, ProviderInfo } from "./models";
import {
  ApiError,
  BusyError,
  basename,
  normalizeMode,
  type Project,
  type RunEvent,
  type SendMessageBody,
  type SessionStatus,
  type SessionSummary,
  type SessionsApi,
  type SessionsEvent,
  type TranscribeBody,
  type TranscribeResult,
  type UploadAttachmentBody,
} from "./sessionsApi";

/** Demo catalog for ``?mock=1``: a local default runtime, a llama-server
 *  with an omni model and a cloud provider. */
const MOCK_PROVIDERS: ProviderInfo[] = [
  {
    id: "default",
    kind: "openai_compat",
    base_url: "http://localhost:11434/v1",
    locality: "local",
    auth_scheme: "bearer",
    key_source: "env:CODEAGENTS_API_KEY",
    has_key: false,
    default: true,
    embeddings: true,
    models: ["general", "code", "listen"],
  },
  {
    id: "llamacpp",
    kind: "openai_compat",
    base_url: "http://127.0.0.1:8080/v1",
    locality: "local",
    auth_scheme: "bearer",
    key_source: "none",
    has_key: false,
    default: false,
    embeddings: false,
    models: ["omni"],
  },
  {
    id: "openrouter",
    kind: "openai_compat",
    base_url: "https://openrouter.ai/api/v1",
    locality: "cloud",
    auth_scheme: "bearer",
    key_source: "env:OPENROUTER_API_KEY",
    has_key: true,
    default: false,
    embeddings: false,
    models: ["muse"],
  },
];

const MOCK_MODELS: ModelInfo[] = [
  { key: "general", name: "gemma4:31b", role: "general", context_tokens: 32768, provider: "default", locality: "local" },
  { key: "code", name: "qwen3.6:27b-coding-nvfp4", role: "coding", context_tokens: 32768, provider: "default", locality: "local" },
  { key: "listen", name: "gemma4:e4b", role: "general", context_tokens: 32768, provider: "default", locality: "local" },
  { key: "omni", name: "qwen3-omni-30b-a3b-instruct", role: "general", context_tokens: 32768, provider: "llamacpp", locality: "local" },
  { key: "muse", name: "meta/muse-spark-1.3", role: "general", context_tokens: 131072, provider: "openrouter", locality: "cloud" },
];

const MOCK_AUDIO: AudioModelRow[] = [
  { key: "general", name: "gemma4:31b", provider: "default", can_listen: false, max_clip_s: null, source: "family" },
  { key: "code", name: "qwen3.6:27b-coding-nvfp4", provider: "default", can_listen: false, max_clip_s: null, source: "default" },
  { key: "listen", name: "gemma4:e4b", provider: "default", can_listen: true, max_clip_s: 30, source: "ollama /api/show" },
  { key: "omni", name: "qwen3-omni-30b-a3b-instruct", provider: "llamacpp", can_listen: true, max_clip_s: null, source: "llama.cpp /props" },
  { key: "muse", name: "meta/muse-spark-1.3", provider: "openrouter", can_listen: false, max_clip_s: null, source: "default" },
];

type StoredAttachment = { chatId: string; attachment: Attachment; dataUrl: string };

type Subscriber<T> = {
  queue: T[];
  wake: (() => void) | null;
  error: Error | null;
  closed: boolean;
};

type ChatRecord = {
  summary: SessionSummary;
  chat: WireChat;
  seq: number;
  /** Events of the current (or most recent) run. */
  runEvents: RunEvent[];
  running: boolean;
  runId: string | null;
  subscribers: Set<Subscriber<RunEvent>>;
  pendingDecision: { id: string; resolve: (approved: boolean) => void } | null;
  cancel: (() => void) | null;
};

export type MockOptions = {
  /** Scripted fake runs on ``sendMessage`` (dev mode). Default false. */
  autoRun?: boolean;
  /** Delay between scripted events, ms. */
  stepMs?: number;
  /** Seed demo projects/chats. */
  seed?: boolean;
  /** Re-send this many already-seen events on every connect (simulates a
   *  server that replays conservatively; clients must dedupe by seq). */
  replayOverlap?: number;
  /** ``false``: no model can listen (``/audio/transcribe`` answers 503). */
  listeners?: boolean;
  now?: () => Date;
};

function abortError(): Error {
  const e = new Error("aborted");
  e.name = "AbortError";
  return e;
}

async function* drain<T>(
  sub: Subscriber<T>,
  signal: AbortSignal,
  isLast: (item: T) => boolean,
  unsubscribe: () => void,
): AsyncGenerator<T> {
  try {
    for (;;) {
      if (signal.aborted) throw abortError();
      if (sub.error) throw sub.error;
      const item = sub.queue.shift();
      if (item !== undefined) {
        yield item;
        if (isLast(item)) return;
        continue;
      }
      if (sub.closed) return;
      await new Promise<void>((resolve) => {
        const onAbort = () => resolve();
        sub.wake = () => {
          signal.removeEventListener("abort", onAbort);
          resolve();
        };
        signal.addEventListener("abort", onAbort, { once: true });
      });
      sub.wake = null;
    }
  } finally {
    unsubscribe();
  }
}

function push<T>(sub: Subscriber<T>, item: T): void {
  sub.queue.push(item);
  sub.wake?.();
}

export class MockSessionsApi implements SessionsApi {
  readonly isMock = true;
  private projects = new Map<string, Project>();
  private chats = new Map<string, ChatRecord>();
  private globalSubs = new Set<Subscriber<SessionsEvent>>();
  private attachments = new Map<string, StoredAttachment>();
  private counter = 0;
  private failConnects = 0;
  private readonly opts: Required<Omit<MockOptions, "now">> & { now: () => Date };
  /** Every ``events(chatId, after)`` call, for assertions. */
  readonly connectLog: Array<{ chatId: string; after: number }> = [];
  /** Every ``uploadFile``: saved under ``root`` (the chat's project). */
  readonly uploads: Array<{ chatId: string; root: string; saved: string; contentBase64: string }> = [];

  constructor(options: MockOptions = {}) {
    this.opts = {
      autoRun: options.autoRun ?? false,
      stepMs: options.stepMs ?? 120,
      seed: options.seed ?? false,
      replayOverlap: options.replayOverlap ?? 0,
      listeners: options.listeners ?? true,
      now: options.now ?? (() => new Date()),
    };
    if (this.opts.seed) this.seedDemo();
  }

  // ── helpers ────────────────────────────────────────────────────────
  private id(prefix: string): string {
    this.counter += 1;
    return `${prefix}_${this.counter.toString(36)}`;
  }

  private iso(): string {
    return this.opts.now().toISOString();
  }

  private record(chatId: string): ChatRecord {
    const rec = this.chats.get(chatId);
    if (!rec) throw new ApiError(404, "chat_not_found", "chat_not_found");
    return rec;
  }

  private broadcast(ev: SessionsEvent): void {
    for (const sub of this.globalSubs) push(sub, ev);
  }

  private setStatus(rec: ChatRecord, status: SessionStatus): void {
    rec.summary = { ...rec.summary, status, updated_at: this.iso() };
    this.broadcast({
      type: "session_status",
      chat_id: rec.summary.id,
      project_id: rec.summary.project_id,
      status,
    });
  }

  // ── test/dev controls ──────────────────────────────────────────────
  /** Start a run without the scripted agent (tests). Returns the run id. */
  startRun(chatId: string, userText: string, mode = "agent", attachments: Attachment[] = []): string {
    const rec = this.record(chatId);
    if (rec.running) throw new BusyError();
    const runId = this.id("r");
    rec.running = true;
    rec.runId = runId;
    rec.runEvents = [];
    const audio: WireContent[] = attachments.map((a) => ({
      type: "audio",
      audio: "",
      path: `${a.attachment_id}.wav`,
      attachment_id: a.attachment_id,
      name: a.name,
      duration_s: a.duration_s,
      mime: a.mime,
    }));
    this.appendMessage(rec, "user", userText, audio);
    rec.summary = { ...rec.summary, inbox_unread: 0 };
    this.setStatus(rec, "running");
    this.emit(chatId, {
      type: "run_start",
      user_text: userText,
      mode,
      model: "mock-model",
      ...(attachments.length ? { attachments } : {}),
    });
    return runId;
  }

  /** Emit one event into the chat's current run (assigns seq/run_id). */
  emit(chatId: string, row: { type: string } & Record<string, unknown>): RunEvent {
    const rec = this.record(chatId);
    rec.seq += 1;
    const ev: RunEvent = { ...row, seq: rec.seq, run_id: rec.runId ?? undefined };
    rec.runEvents.push(ev);
    for (const sub of rec.subscribers) push(sub, ev);
    return ev;
  }

  /** Finish the current run; ``assistantText`` is persisted to the chat. */
  endRun(
    chatId: string,
    status: "completed" | "cancelled" | "error" = "completed",
    assistantText = "",
  ): void {
    const rec = this.record(chatId);
    if (!rec.running) return;
    if (assistantText) this.appendMessage(rec, "assistant", assistantText);
    rec.running = false;
    rec.pendingDecision = null;
    rec.cancel = null;
    this.emit(chatId, { type: "run_end", status });
    for (const sub of rec.subscribers) sub.closed = true;
    this.setStatus(rec, status === "error" ? "error" : "idle");
  }

  /** Break every open ``events`` stream of ``chatId`` (simulated drop). */
  dropStreams(chatId: string): void {
    const rec = this.record(chatId);
    for (const sub of rec.subscribers) {
      sub.error = new Error("connection dropped");
      sub.wake?.();
    }
  }

  /** Make the next ``n`` ``events`` connects fail immediately. */
  failNextConnects(n: number): void {
    this.failConnects = n;
  }

  /** Simulate a server restart: open streams drop, live runs are gone and
   *  every chat's ``seq`` starts again at 0 (stored chats survive). */
  restart(): void {
    for (const rec of this.chats.values()) {
      for (const sub of rec.subscribers) {
        sub.error = new Error("server restarted");
        sub.wake?.();
      }
      rec.subscribers.clear();
      rec.cancel?.();
      rec.seq = 0;
      rec.runEvents = [];
      rec.running = false;
      rec.runId = null;
      rec.pendingDecision = null;
      rec.cancel = null;
      if (rec.summary.status !== "idle") rec.summary = { ...rec.summary, status: "idle" };
    }
  }

  deliverInbox(targetChatId: string, fromChatId: string, preview: string): void {
    const rec = this.record(targetChatId);
    rec.summary = { ...rec.summary, inbox_unread: rec.summary.inbox_unread + 1 };
    this.broadcast({ type: "inbox", chat_id: targetChatId, from_chat_id: fromChatId, preview });
  }

  private appendMessage(rec: ChatRecord, role: string, text: string, extra: WireContent[] = []): void {
    const index =
      rec.chat.messages.length === 0
        ? 0
        : Math.max(...rec.chat.messages.map((m) => m.index)) + 1;
    const content: WireContent[] = text || extra.length === 0 ? [{ type: "text", text }, ...extra] : extra;
    const msg: WireMessage = { role, index, content };
    rec.chat = { ...rec.chat, messages: [...rec.chat.messages, msg] };
    rec.summary = { ...rec.summary, updated_at: this.iso() };
  }

  private addProject(root: string, name?: string): Project {
    const now = this.iso();
    const p: Project = {
      id: this.id("p"),
      name: name?.trim() || basename(root) || root,
      root,
      created_at: now,
      updated_at: now,
    };
    this.projects.set(p.id, p);
    return p;
  }

  private addChat(projectId: string | null, title: string, mode = "agent"): ChatRecord {
    const id = this.id("c");
    const project = projectId ? this.projects.get(projectId) : undefined;
    const rec: ChatRecord = {
      summary: {
        id,
        project_id: projectId,
        title,
        updated_at: this.iso(),
        status: "idle",
        mode: normalizeMode(mode),
        last_model: null,
        inbox_unread: 0,
      },
      chat: {
        id,
        messages: [],
        meta: {
          title,
          project_id: projectId,
          workspace: project?.root ?? "",
          cwd: project?.root ?? "",
          mode,
        },
      },
      seq: 0,
      runEvents: [],
      running: false,
      runId: null,
      subscribers: new Set(),
      pendingDecision: null,
      cancel: null,
    };
    this.chats.set(id, rec);
    return rec;
  }

  private seedDemo(): void {
    const games = this.addProject("~/CodeAgents/toy-games", "toy-games");
    const papers = this.addProject("~/CodeAgents/papers", "papers");
    const snake = this.addChat(games.id, "Snake in a single HTML file");
    this.appendMessage(snake, "user", "Make a tiny snake game in `snake/index.html`.");
    this.appendMessage(
      snake,
      "assistant",
      "Done — open `snake/index.html:1` in a browser. Arrow keys steer; the speed ramps up every 5 apples.",
    );
    this.addChat(games.id, "Breakout clone", "plan");
    const lit = this.addChat(papers.id, "Survey: diffusion for robotics", "research");
    this.appendMessage(lit, "user", "Find 5 recent papers on diffusion policies for robot manipulation.");
    this.appendMessage(lit, "assistant", "Here is a short list with one-line summaries…");
    this.addChat(papers.id, "Summarise attention.pdf", "ask");
  }

  // ── SessionsApi ────────────────────────────────────────────────────
  async listProjects(): Promise<Project[]> {
    if (this.projects.size === 0) this.addProject("~/CodeAgents", "CodeAgents");
    return [...this.projects.values()].sort((a, b) => b.created_at.localeCompare(a.created_at));
  }

  async createProject(root: string, name?: string): Promise<Project> {
    const resolved = root.trim().replace(/\/+$/, "") || root;
    for (const p of this.projects.values()) if (p.root === resolved) return p;
    return this.addProject(resolved, name);
  }

  async renameProject(id: string, name: string): Promise<Project> {
    const p = this.projects.get(id);
    if (!p) throw new Error("project_not_found");
    const next = { ...p, name, updated_at: this.iso() };
    this.projects.set(id, next);
    return next;
  }

  async deleteProject(id: string): Promise<void> {
    this.projects.delete(id);
    for (const rec of this.chats.values()) {
      if (rec.summary.project_id === id) rec.summary = { ...rec.summary, project_id: null };
    }
  }

  private sorted(list: ChatRecord[]): SessionSummary[] {
    return list
      .map((r) => ({ ...r.summary }))
      .sort((a, b) => b.updated_at.localeCompare(a.updated_at));
  }

  async listProjectChats(projectId: string): Promise<SessionSummary[]> {
    return this.sorted([...this.chats.values()].filter((r) => r.summary.project_id === projectId));
  }

  async listUnassignedChats(): Promise<SessionSummary[]> {
    return this.sorted([...this.chats.values()].filter((r) => r.summary.project_id === null));
  }

  async createChat(
    projectId: string,
    opts: { title?: string; mode?: string; model?: string } = {},
  ): Promise<SessionSummary> {
    if (!this.projects.has(projectId)) throw new Error("project_not_found");
    const rec = this.addChat(projectId, opts.title || "New chat", opts.mode || "agent");
    if (opts.model) rec.summary = { ...rec.summary, last_model: opts.model };
    return { ...rec.summary };
  }

  async loadChat(chatId: string): Promise<WireChat> {
    const rec = this.record(chatId);
    return { ...rec.chat, meta: { ...rec.chat.meta, title: rec.summary.title } };
  }

  async renameChat(chatId: string, title: string): Promise<void> {
    const rec = this.record(chatId);
    rec.summary = { ...rec.summary, title };
    this.broadcast({ type: "chat_updated", chat_id: chatId, project_id: rec.summary.project_id, title });
  }

  async deleteChat(chatId: string): Promise<void> {
    this.chats.delete(chatId);
  }

  async autoTitle(chatId: string, prompt: string): Promise<string> {
    const title = prompt.replace(/\s+/g, " ").trim().slice(0, 40) || "Untitled";
    await this.renameChat(chatId, title);
    return title;
  }

  async sendMessage(chatId: string, body: SendMessageBody): Promise<{ run_id: string; chat_id: string }> {
    const rec = this.record(chatId);
    if (rec.running) throw new BusyError();
    const files: Attachment[] = [];
    for (const id of new Set(body.attachments ?? [])) {
      const stored = this.attachments.get(id);
      if (!stored || stored.chatId !== chatId) {
        throw new ApiError(400, `unknown attachment: ${id}`, `unknown attachment: ${id}`);
      }
      files.push(stored.attachment);
    }
    if (!body.text.trim() && files.length === 0) throw new ApiError(400, "text is required", "text is required");
    const mode = body.mode || rec.summary.mode;
    rec.summary = {
      ...rec.summary,
      mode: normalizeMode(mode),
      last_model: body.model || rec.summary.last_model,
    };
    const runId = this.startRun(chatId, body.text, mode, files);
    if (this.opts.autoRun) {
      const said = body.text || `(voice message: ${files.map((f) => f.name).join(", ")})`;
      void this.script(chatId, runId, said, mode, body.model ?? "", files.length);
    }
    return { run_id: runId, chat_id: chatId };
  }

  async uploadFile(chatId: string, filename: string, contentBase64: string): Promise<string> {
    const rec = this.record(chatId);
    const name = filename.split(/[\\/]/).pop() ?? "";
    if (!name || name === "." || name === "..") throw new ApiError(400, "invalid filename", "invalid filename");
    const saved = `.codeagents/uploads/${name}`;
    const root = String(rec.chat.meta.workspace ?? "");
    this.uploads.push({ chatId, root, saved, contentBase64 });
    return saved;
  }

  // ── audio + model catalog ──────────────────────────────────────────
  async uploadAttachment(chatId: string, body: UploadAttachmentBody): Promise<Attachment> {
    this.record(chatId);
    const parsed = splitDataUrl(body.content_base64);
    const base64 = parsed ? parsed.base64 : body.content_base64.trim();
    const mime = baseMime(body.mime) || parsed?.mime || "audio/webm";
    if (!mime.startsWith("audio/")) {
      throw new ApiError(400, `not an audio file (${mime})`, `not an audio file (${mime})`);
    }
    const bytes = Math.floor((base64.replace(/=+$/, "").length * 3) / 4);
    if (bytes < 64) throw new ApiError(400, "recording is too short", "recording is too short");
    // Rough opus bitrate (~48 kbit/s); the real server measures it.
    const duration = Math.max(0.5, Math.round(bytes / 600) / 10);
    const attachment: Attachment = {
      attachment_id: `a_${this.id("a").slice(2).padStart(12, "0")}`,
      kind: "audio",
      name: body.filename?.split(/[\\/]/).pop() || `recording.webm`,
      mime,
      bytes,
      duration_s: duration,
    };
    this.attachments.set(attachment.attachment_id, {
      chatId,
      attachment,
      dataUrl: `data:${mime};base64,${base64}`,
    });
    return attachment;
  }

  attachmentUrl(chatId: string, attachmentId: string): string {
    const stored = this.attachments.get(attachmentId);
    return stored && stored.chatId === chatId ? stored.dataUrl : "";
  }

  async transcribe(body: TranscribeBody): Promise<TranscribeResult> {
    await new Promise((r) => setTimeout(r, this.opts.stepMs * 3));
    if (!this.opts.listeners) {
      throw new ApiError(503, "no_audio_model", "No configured or installed model can listen to audio.");
    }
    const row = body.model ? this.audioRow(body.model) : null;
    if (row && !row.can_listen) {
      throw new ApiError(400, "model_cannot_listen", `Model '${row.name}' cannot listen to audio.`);
    }
    return { text: "this is a mock transcription", model: row?.name ?? "gemma4:e4b", duration_s: 2.4 };
  }

  private audioRow(model: string): AudioModelRow {
    const found = MOCK_AUDIO.find((r) => r.key === model || r.name === model);
    const row = found ?? {
      key: model,
      name: model,
      provider: "default",
      can_listen: /e[24]b|omni/i.test(model),
      max_clip_s: null,
      source: "family",
    };
    return this.opts.listeners ? row : { ...row, can_listen: false };
  }

  async audioModels(model?: string): Promise<AudioModelsResult> {
    const rows = model ? [this.audioRow(model)] : MOCK_AUDIO.map((r) => this.audioRow(r.key));
    const all = MOCK_AUDIO.map((r) => this.audioRow(r.key));
    return { models: rows, transcribe_model: all.find((r) => r.can_listen)?.name ?? null };
  }

  async listModels(): Promise<ModelInfo[]> {
    return MOCK_MODELS.map((m) => ({ ...m }));
  }

  async listProviders(health = false): Promise<ProviderInfo[]> {
    if (health) await new Promise((r) => setTimeout(r, this.opts.stepMs * 4));
    return MOCK_PROVIDERS.map((p) =>
      health
        ? p.id === "llamacpp"
          ? { ...p, healthy: false, error: "<urlopen error [Errno 61] Connection refused>" }
          : { ...p, healthy: true }
        : { ...p },
    );
  }

  async cancelRun(chatId: string): Promise<boolean> {
    const rec = this.record(chatId);
    if (!rec.running) return false;
    rec.cancel?.();
    this.endRun(chatId, "cancelled");
    return true;
  }

  async confirmTool(decisionId: string, approved: boolean): Promise<void> {
    for (const rec of this.chats.values()) {
      if (rec.pendingDecision?.id === decisionId) {
        const { resolve } = rec.pendingDecision;
        rec.pendingDecision = null;
        this.setStatus(rec, "running");
        resolve(approved);
        return;
      }
    }
    throw new Error("decision_not_found");
  }

  events(chatId: string, after: number, signal: AbortSignal): AsyncIterable<RunEvent> {
    this.connectLog.push({ chatId, after });
    if (this.failConnects > 0) {
      this.failConnects -= 1;
      return (async function* fail(): AsyncGenerator<RunEvent> {
        throw new Error("connect failed");
      })();
    }
    const rec = this.record(chatId);
    // A cursor beyond the latest seq is stale (the server restarted since
    // the client saw it): replay the running run from its start, or idle.
    const cursor = after > rec.seq ? (rec.running ? 0 : rec.seq) : after;
    const from = Math.max(0, cursor - this.opts.replayOverlap);
    const replay = rec.runEvents.filter((e) => (e.seq ?? 0) > from);
    const sub: Subscriber<RunEvent> = {
      queue: [],
      wake: null,
      error: null,
      closed: false,
    };
    if (!rec.runEvents.some((e) => (e.seq ?? 0) > cursor) && !rec.running) {
      sub.queue.push({ type: "idle", seq: rec.seq });
      sub.closed = true;
    } else {
      sub.queue.push(...replay);
      if (rec.running) rec.subscribers.add(sub);
      else sub.closed = true;
    }
    return drain(
      sub,
      signal,
      (e) => e.type === "run_end" || e.type === "idle",
      () => rec.subscribers.delete(sub),
    );
  }

  sessionsStream(signal: AbortSignal): AsyncIterable<SessionsEvent> {
    const sub: Subscriber<SessionsEvent> = {
      queue: [{ type: "ping" }],
      wake: null,
      error: null,
      closed: false,
    };
    this.globalSubs.add(sub);
    return drain(sub, signal, () => false, () => this.globalSubs.delete(sub));
  }

  // ── scripted fake agent (dev) ──────────────────────────────────────
  private async script(
    chatId: string,
    runId: string,
    text: string,
    mode: string,
    model = "",
    audioCount = 0,
  ): Promise<void> {
    let cancelled = false;
    const rec = this.record(chatId);
    rec.cancel = () => {
      cancelled = true;
    };
    const live = () => !cancelled && this.chats.has(chatId) && rec.runId === runId && rec.running;
    const wait = (ms = this.opts.stepMs) => new Promise((r) => setTimeout(r, ms));
    const step = async (row: { type: string } & Record<string, unknown>) => {
      if (!live()) return false;
      this.emit(chatId, row);
      await wait();
      return live();
    };

    if (!(await step({ type: "model_info", model: model || "mock-model" }))) return;
    if (audioCount > 0 && !this.audioRow(model || "general").can_listen) {
      const message = `${audioCount} audio attachment sent to '${model || "gemma4:31b"}' as a text placeholder: this model cannot listen to audio`;
      if (!(await step({ type: "notice", level: "warn", message }))) return;
    }
    if (!(await step({ type: "thinking", content: `Looking at the request (${mode} mode)…` }))) return;
    if (!(await step({ type: "tool_call_start", index: 0, name: "list_dir" }))) return;
    if (!(await step({ type: "tool_call", name: "list_dir", arguments: '{"path": "src"}' }))) return;
    if (!(await step({ type: "tool_result", name: "list_dir", result: '["App.tsx", "main.tsx", "lib/"]' }))) return;

    if (mode === "agent") {
      const args = JSON.stringify({ path: "notes/todo.md", content: `- ${text.slice(0, 60)}` });
      if (!(await step({ type: "tool_call_start", index: 1, name: "write_file" }))) return;
      if (!(await step({ type: "tool_call", name: "write_file", arguments: args }))) return;
      const decisionId = this.id("d");
      const approved = await new Promise<boolean>((resolve) => {
        rec.pendingDecision = { id: decisionId, resolve };
        this.emit(chatId, {
          type: "tool_pending",
          decision_id: decisionId,
          name: "write_file",
          arguments: args,
          warning: "Writes a file inside the project.",
        });
        this.setStatus(rec, "awaiting_approval");
      });
      if (!live()) return;
      const result = approved
        ? '{"status": "ok", "path": "notes/todo.md"}'
        : '{"status": "rejected_by_user", "tool": "write_file"}';
      if (!(await step({ type: "tool_result", name: "write_file", result }))) return;
    }

    const reply =
      `Mock reply for **${mode}** mode.\n\n` +
      "I looked at `src/App.tsx:12` and `src/lib/api.ts`.\n\n" +
      "```ts\nconst answer = 42;\n```\n\n" +
      `You said: ${text}`;
    for (const chunk of reply.match(/.{1,18}/gs) ?? []) {
      if (!(await step({ type: "delta", content: chunk }))) return;
    }
    if (
      !(await step({
        type: "context_usage",
        prompt_tokens: 1200,
        completion_tokens: 180,
        total_tokens: 1380,
        context_window: 32768,
      }))
    )
      return;
    if (!(await step({ type: "done", model: "mock-model", stop_reason: "completed" }))) return;
    this.endRun(chatId, "completed", reply);
  }
}

export function createMockSessionsApi(options?: MockOptions): MockSessionsApi {
  return new MockSessionsApi(options);
}
