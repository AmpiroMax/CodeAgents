/**
 * In-memory implementation of ``SessionsApi`` (docs/api-sessions-v2.md).
 *
 * Two uses:
 * - tests drive it manually (``startRun`` / ``emit`` / ``endRun`` /
 *   ``dropStreams``) to exercise seq replay and reconnect bookkeeping;
 * - ``npm run dev`` with ``?mock=1`` (or ``VITE_MOCK=1``) runs scripted fake
 *   agent runs so the UI can be developed without the Python backend.
 */
import { DecisionClosedError, type WireChat, type WireContent, type WireMessage } from "./api";
import { baseMime, splitDataUrl, type Attachment, type AudioModelRow, type AudioModelsResult } from "./audio";
import type { ModelInfo, ProviderInfo } from "./models";
import {
  ApiError,
  BusyError,
  basename,
  normalizeMode,
  type CreateChatOptions,
  type PermissionLevel,
  type Project,
  type ReasoningOptions,
  type RunEvent,
  type SendMessageBody,
  type SendMessageResult,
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
const MOCK_PROVIDERS: Omit<ProviderInfo, "models">[] = [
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
  },
];

const MOCK_MODELS: (ModelInfo & { provider: string })[] = [
  { key: "general", name: "gemma4:31b", role: "general", context_tokens: 32768, provider: "default", locality: "local" },
  { key: "code", name: "qwen3.6:27b-coding-nvfp4", role: "coding", context_tokens: 32768, provider: "default", locality: "local" },
  { key: "listen", name: "gemma4:e4b", role: "general", context_tokens: 32768, provider: "default", locality: "local" },
  { key: "omni", name: "qwen3-omni-30b-a3b-instruct", role: "general", context_tokens: 32768, provider: "llamacpp", locality: "local" },
  { key: "gemma4_llamacpp", name: "registry.ollama.ai/library/gemma4:31b", role: "general", context_tokens: 4096, provider: "llamacpp", locality: "local" },
  { key: "gpt_oss_llamacpp", name: "gpt-oss-20b-llamacpp", role: "coding", context_tokens: 4096, provider: "llamacpp", locality: "local" },
  { key: "muse", name: "meta/muse-spark-1.3", role: "general", context_tokens: 131072, provider: "openrouter", locality: "cloud" },
];

const audioCapabilities: Record<string, Pick<AudioModelRow, "can_listen" | "max_clip_s" | "source">> = {
  general: { can_listen: false, max_clip_s: null, source: "family" },
  code: { can_listen: false, max_clip_s: null, source: "default" },
  listen: { can_listen: true, max_clip_s: 30, source: "ollama /api/show" },
  omni: { can_listen: true, max_clip_s: null, source: "llama.cpp /props" },
  muse: { can_listen: false, max_clip_s: null, source: "default" },
};

const MOCK_AUDIO: AudioModelRow[] = MOCK_MODELS.flatMap(({ key, name, provider }) => {
  const capabilities = audioCapabilities[key];
  return capabilities ? [{ key, name, provider, ...capabilities }] : [];
});
const mockProviders: ProviderInfo[] = MOCK_PROVIDERS.map((provider) => ({
  ...provider,
  models: MOCK_MODELS.filter((model) => model.provider === provider.id).map((model) => model.key),
}));

type StoredAttachment = { attachment: Attachment; dataUrl: string };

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
  previousEvents: RunEvent[];
  queued: { body: SendMessageBody; files: Attachment[]; runId: string }[];
  attachments: Map<string, StoredAttachment>;
  running: boolean;
  runId: string | null;
  subscribers: Set<Subscriber<RunEvent>>;
  permissionLevel?: PermissionLevel;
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
  /** Allow the demo llama.cpp provider's model to be started from Providers. */
  managedLlama?: boolean;
  now?: () => Date;
};

function abortError(): Error {
  const e = new Error("aborted");
  e.name = "AbortError";
  return e;
}

function subscribe<T>(
  queue: T[],
  signal: AbortSignal,
  subscribers?: Set<Subscriber<T>>,
  isLast?: (item: T) => boolean,
): AsyncGenerator<T> {
  const sub: Subscriber<T> = { queue, wake: null, error: null, closed: !subscribers };
  subscribers?.add(sub);
  return drain(sub, signal, isLast, () => subscribers?.delete(sub));
}

async function* drain<T>(
  sub: Subscriber<T>,
  signal: AbortSignal,
  isLast: ((item: T) => boolean) | undefined,
  unsubscribe: () => void,
): AsyncGenerator<T> {
  let head = 0;
  try {
    for (;;) {
      if (signal.aborted) throw abortError();
      if (sub.error) throw sub.error;
      if (head < sub.queue.length) {
        const item = sub.queue[head++];
        // Compact only after a batch, so replay is linear and live queues
        // release consumed rows even when the producer stays ahead.
        if (head === sub.queue.length) {
          sub.queue.length = 0;
          head = 0;
        } else if (head >= 1024 && head * 2 >= sub.queue.length) {
          sub.queue = sub.queue.slice(head);
          head = 0;
        }
        yield item;
        if (isLast?.(item)) return;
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
  private counter = 0;
  private failConnects = 0;
  private activeLlamaModel: string | null = null;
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
      managedLlama: options.managedLlama ?? false,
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
  startRun(
    chatId: string,
    userText: string,
    mode = "agent",
    attachments: Attachment[] = [],
    runId?: string,
    permissionLevel?: PermissionLevel,
  ): string {
    const rec = this.record(chatId);
    if (rec.running) throw new BusyError();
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
    return this.beginRun(rec, userText, normalizeMode(mode), attachments, runId, permissionLevel);
  }

  /** ``run_start`` for a user message that is already stored. */
  private beginRun(
    rec: ChatRecord,
    userText: string,
    mode: string,
    attachments: ReadonlyArray<Record<string, unknown>>,
    runId = this.id("r"),
    permissionLevel: PermissionLevel = "default",
  ): string {
    const messageIndex = rec.chat.messages.at(-1)?.index;
    const meta = rec.chat.meta;
    const messageModes = { ...(meta.message_modes as Record<string, string> | undefined) };
    if (messageIndex !== undefined) messageModes[messageIndex] = mode;
    rec.chat = { ...rec.chat, meta: { ...meta, mode, message_modes: messageModes } };
    rec.summary = { ...rec.summary, mode: normalizeMode(mode) };
    rec.running = true;
    rec.runId = runId;
    rec.previousEvents = rec.runEvents;
    rec.runEvents = [];
    this.setStatus(rec, "running");
    rec.permissionLevel = mode === "agent" ? permissionLevel : "default";
    this.emit(rec.summary.id, {
      type: "run_start",
      permission_level: mode === "agent" ? permissionLevel : "default",
      user_text: userText,
      mode,
      model: rec.summary.last_model || "mock-model",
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
    assistantText?: string,
  ): void {
    const rec = this.record(chatId);
    if (!rec.running) return;
    const reply = assistantText ?? this.partialReply(rec);
    if (reply) this.appendMessage(rec, "assistant", reply);
    // Like the server: how the run ended, for the stop banner after a reload.
    let done: RunEvent | undefined;
    let usage: RunEvent | undefined;
    let model: RunEvent | undefined;
    for (let i = rec.runEvents.length - 1; i >= 0; i--) {
      const event = rec.runEvents[i];
      if (event.type === "done") done ??= event;
      if (event.type === "context_usage") usage ??= event;
      if (event.type === "model_info") model ??= event;
      if (done && usage && model) break;
    }
    rec.chat = {
      ...rec.chat,
      meta: {
        ...rec.chat.meta,
        last_run: {
          run_id: rec.runId,
          status,
          ended_at: this.iso(),
          ...(done ? { stop_reason: done.stop_reason || "completed" } : {}),
          ...(model?.model ? { model: model.model } : {}),
          ...(usage
            ? {
                usage: Object.fromEntries(
                  Object.entries(usage).filter(([k]) => !["type", "seq", "run_id"].includes(k)),
                ),
              }
            : {}),
        },
      },
    };
    rec.running = false;
    rec.pendingDecision?.resolve(false);
    rec.pendingDecision = null;
    rec.cancel = null;
    this.emit(chatId, { type: "run_end", status });
    for (const sub of rec.subscribers) sub.closed = true;
    this.setStatus(rec, status === "error" ? "error" : "idle");
    const next = rec.queued.shift();
    if (next) this.startMessage(rec, next.body, next.files, next.runId);
  }

  private failStreams(rec: ChatRecord, message: string): void {
    for (const sub of rec.subscribers) {
      sub.error = new Error(message);
      sub.wake?.();
    }
  }

  /** Break every open ``events`` stream of ``chatId`` (simulated drop). */
  dropStreams(chatId: string): void {
    this.failStreams(this.record(chatId), "connection dropped");
  }

  /** Make the next ``n`` ``events`` connects fail immediately. */
  failNextConnects(n: number): void {
    this.failConnects = n;
  }

  /** Simulate a server restart: open streams drop, live runs are gone and
   *  every chat's ``seq`` starts again at 0 (stored chats survive). */
  restart(): void {
    this.activeLlamaModel = null;
    for (const rec of this.chats.values()) {
      this.failStreams(rec, "server restarted");
      rec.subscribers.clear();
      rec.cancel?.();
      rec.queued = [];
      rec.previousEvents = [];
      rec.pendingDecision?.resolve(false);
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
          mode: normalizeMode(mode),
        },
      },
      seq: 0,
      runEvents: [],
      previousEvents: [],
      queued: [],
      attachments: new Map(),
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
    const lit = this.addChat(papers.id, "Survey: diffusion for robotics", "ask");
    this.appendMessage(lit, "user", "Find 5 recent papers on diffusion policies for robot manipulation.");
    this.appendMessage(lit, "assistant", "Here is a short list with one-line summaries…");
    this.addChat(papers.id, "Summarise attention.pdf", "ask");
    // A voice message the speech-to-text misheard, and a run that stalled:
    // «Исправить расшифровку» and the stop banner (try "#stall" / "#limit"
    // in a message for more).
    const voice = this.addChat(games.id, "Погода голосом");
    const recording = "a_00000000demo";
    voice.attachments.set(recording, {
      attachment: { attachment_id: recording, kind: "audio", name: "voice.webm", mime: "audio/webm", bytes: 0, duration_s: 3.2 },
      dataUrl: "",
    });
    this.appendMessage(voice, "user", "", [
      {
        type: "audio",
        audio: "найди погоду в масве на сегодня",
        path: `${recording}.wav`,
        attachment_id: recording,
        name: "voice.webm",
        duration_s: 3.2,
        mime: "audio/webm",
      },
    ]);
    this.appendMessage(voice, "assistant", "Ищу погоду в городе «Масва»…");
    voice.chat = {
      ...voice.chat,
      meta: {
        ...voice.chat.meta,
        last_run: {
          run_id: "r_demo",
          status: "error",
          stop_reason: "stalled",
          model: "qwen3:32b",
          ended_at: this.iso(),
          usage: {
            prompt_tokens: 21500,
            completion_tokens: 40,
            total_tokens: 21540,
            context_window: 32768,
            tokens_per_second: 4.2,
          },
        },
      },
    };
  }

  // ── SessionsApi ────────────────────────────────────────────────────
  async listProjects(): Promise<Project[]> {
    if (this.projects.size === 0) this.addProject("~/CodeAgents", "CodeAgents");
    return [...this.projects.values()].sort((a, b) => b.created_at.localeCompare(a.created_at));
  }

  async createProject(root: string | null, name?: string, purpose?: "standalone-chat"): Promise<Project> {
    if (root === null && purpose !== "standalone-chat" && name) {
      const letters = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя";
      const latin = "a b v g d e e zh z i y k l m n o p r s t u f kh ts ch sh shch  y  e yu ya".split(" ");
      const folded = Array.from(name.normalize("NFKC").toLowerCase(), c => latin[letters.indexOf(c)] ?? c).join("");
      const stem = folded.normalize("NFKD").replace(/\p{M}/gu, "").replace(/[^a-z0-9._+-]+/g, "-")
        .replace(/^[._-]+|[._-]+$/g, "").slice(0, 120) || "project";
      const base = `~/Documents/CodeAgents/${stem}`;
      const used = new Set([...this.projects.values()].map(project => project.root));
      root = base;
      for (let n = 2; used.has(root); n++) root = `${base}-${n}`;
    }
    root ??= `~/Documents/CodeAgents/chat-${crypto.randomUUID()}`;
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
    opts: CreateChatOptions = {},
  ): Promise<SessionSummary> {
    if (!this.projects.has(projectId)) throw new Error("project_not_found");
    const rec = this.addChat(projectId, opts.title || "New chat", opts.mode || "agent");
    if (opts.model) rec.summary = { ...rec.summary, last_model: opts.model };
    if (opts.model && opts.reasoning_effort) {
      await this.setReasoningEffort(rec.summary.id, opts.model, opts.reasoning_effort);
    }
    return { ...rec.summary };
  }

  async loadChat(chatId: string): Promise<WireChat> {
    const rec = this.record(chatId);
    return { ...rec.chat, meta: { ...rec.chat.meta, title: rec.summary.title } };
  }

  async reasoningOptions(model: string): Promise<ReasoningOptions> {
    const key = MOCK_MODELS.find((row) => row.key === model || row.name === model)?.key ?? null;
    if (key === "code") return { key, levels: ["none", "low", "medium", "high", "xhigh"], default: "low" };
    if (key === "gpt_oss_llamacpp") return { key, levels: ["low", "medium", "high"], default: "low" };
    if (key === "general" || key === "gemma4_llamacpp") return { key, levels: ["none", "on"], default: "on" };
    return { key, levels: [], default: null };
  }

  async setReasoningEffort(chatId: string, model: string, effort: string | null): Promise<void> {
    const { key, levels } = await this.reasoningOptions(model);
    if (!key || (effort !== null && !levels.includes(effort))) {
      throw new ApiError(400, "invalid_reasoning_effort", "Reasoning effort unavailable");
    }
    const record = this.record(chatId);
    const meta = { ...record.chat.meta };
    const preferences = { ...(meta.reasoning_effort as Record<string, string> | undefined) };
    if (effort === null) delete preferences[key];
    else preferences[key] = effort;
    record.chat = { ...record.chat, meta: { ...meta, reasoning_effort: preferences } };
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

  async sendMessage(chatId: string, body: SendMessageBody): Promise<SendMessageResult> {
    let rec = this.record(chatId);
    if (rec.running && (!body.when_busy || body.when_busy === "reject")) throw new BusyError();
    const files: Attachment[] = [];
    for (const id of new Set(body.attachments ?? [])) {
      const stored = rec.attachments.get(id);
      if (!stored) {
        throw new ApiError(400, `unknown attachment: ${id}`, `unknown attachment: ${id}`);
      }
      files.push(stored.attachment);
    }
    const title = body.text?.trim() ?? "";
    if (!title && files.length === 0) throw new ApiError(400, "text is required", "text is required");
    const runId = this.id("r");
    if (rec.running && (body.when_busy === "after" || body.when_busy === "interrupt")) {
      rec.queued.push({ body: { ...body }, files, runId });
      if (body.when_busy === "interrupt") await this.cancelRun(chatId, rec.runId ?? undefined);
      return { run_id: runId, chat_id: chatId, queued: true };
    }
    if (rec.running && body.when_busy === "parallel") {
      const child = this.addChat(rec.summary.project_id, `↳ ${title.slice(0, 60) || "Follow-up"}`, rec.summary.mode);
      child.chat.meta = { ...child.chat.meta, parent_chat_id: chatId, cwd: rec.chat.meta.cwd };
      child.summary.last_model = rec.summary.last_model;
      child.chat.messages = structuredClone(rec.chat.messages);
      const audioIds = new Set(files.map((f) => f.attachment_id));
      for (const m of child.chat.messages) {
        for (const part of m.content) {
          if (part.type === "audio" && typeof part.attachment_id === "string") audioIds.add(part.attachment_id);
        }
      }
      for (const id of audioIds) {
        const recording = rec.attachments.get(id);
        if (recording) child.attachments.set(id, recording);
      }
      const partial = this.partialReply(rec);
      if (partial) this.appendMessage(child, "assistant", partial);
      rec = child;
      this.broadcast({ type: "chat_updated", chat_id: child.summary.id, project_id: child.summary.project_id, title: child.summary.title });
    }
    this.startMessage(rec, body, files, runId);
    return { run_id: runId, chat_id: rec.summary.id };
  }

  private partialReply(rec: ChatRecord): string {
    let text = "";
    for (const event of rec.runEvents) {
      if (event.type === "delta") text += event.content ?? "";
      if (event.type === "retract" && typeof event.text === "string" && event.text && text.endsWith(event.text)) {
        text = text.slice(0, -event.text.length);
      }
    }
    return text;
  }

  private startMessage(rec: ChatRecord, body: SendMessageBody, files: Attachment[], runId: string): void {
    const chatId = rec.summary.id;
    const mode = normalizeMode(body.mode ?? rec.summary.mode);
    rec.summary = {
      ...rec.summary,
      last_model: body.model || rec.summary.last_model,
    };
    this.startRun(chatId, body.text ?? "", mode, files, runId, body.permission_level);
    if (this.opts.autoRun) {
      const said = body.text || `(voice message: ${files.map((f) => f.name).join(", ")})`;
      void this.script(chatId, runId, said, mode, body.model ?? "", files.length);
    }
  }

  private userMessageAt(rec: ChatRecord, messageIndex: number): { pos: number; message: WireMessage } {
    const pos = rec.chat.messages.findIndex((m) => m.index === messageIndex);
    if (pos < 0) throw new ApiError(404, "message_not_found", "message_not_found");
    const message = rec.chat.messages[pos]!;
    if (message.role !== "user") {
      throw new ApiError(400, `message ${messageIndex} is not a user message`, `message ${messageIndex} is not a user message`);
    }
    return { pos, message };
  }

  async setTranscript(
    chatId: string,
    messageIndex: number,
    transcript: string,
    attachmentId?: string | null,
  ): Promise<void> {
    const rec = this.record(chatId);
    if (rec.running) throw new BusyError();
    const text = transcript.trim();
    if (!text) throw new ApiError(400, "transcript must be a non-empty string", "transcript must be a non-empty string");
    const { pos, message } = this.userMessageAt(rec, messageIndex);
    const slots = message.content
      .map((block, i) => ({ block, i }))
      .filter(
        ({ block }) =>
          block.type === "audio" &&
          typeof block.path === "string" &&
          (!attachmentId || block.attachment_id === attachmentId),
      );
    if (slots.length !== 1) {
      const why = slots.length ? "several recordings: pass attachment_id" : "no voice recording";
      throw new ApiError(400, `message ${messageIndex} has ${why}`, `message ${messageIndex} has ${why}`);
    }
    const { block, i } = slots[0]!;
    const meta = { ...((block.meta as Record<string, unknown> | undefined) ?? {}) };
    if (!meta.transcript_edited) meta.transcript_original = block.audio ?? "";
    meta.transcript_edited = true;
    const content = [...message.content];
    content[i] = { ...block, audio: text, meta };
    const messages = [...rec.chat.messages];
    messages[pos] = { ...message, content };
    rec.chat = { ...rec.chat, messages };
  }

  async rerunMessage(
    chatId: string,
    messageIndex: number,
    opts: Parameters<SessionsApi["rerunMessage"]>[2] = {},
  ): Promise<{ run_id: string; chat_id: string }> {
    const rec = this.record(chatId);
    if (rec.running) throw new BusyError();
    const { pos, message } = this.userMessageAt(rec, messageIndex);
    rec.chat = { ...rec.chat, messages: rec.chat.messages.slice(0, pos + 1) };
    const text = message.content
      .filter((b) => b.type === "text" && typeof b.text === "string")
      .map((b) => String(b.text))
      .join("\n\n");
    const recordings = message.content
      .filter((b) => b.type === "audio" && typeof b.attachment_id === "string")
      .map((b) => ({
        attachment_id: b.attachment_id,
        kind: "audio",
        name: b.name,
        mime: b.mime,
        duration_s: b.duration_s,
        ...(typeof b.audio === "string" && b.audio ? { transcript: b.audio } : {}),
      }));
    const mode = normalizeMode(opts.mode ?? rec.summary.mode);
    rec.summary = {
      ...rec.summary,
      last_model: opts.model || rec.summary.last_model,
    };
    const runId = this.beginRun(rec, text, mode, recordings, undefined, opts.permission_level);
    if (this.opts.autoRun) {
      const said = text || recordings.map((r) => String(r.transcript ?? r.name)).join(", ");
      void this.script(chatId, runId, said, mode, opts.model ?? "", 0);
    }
    return { run_id: runId, chat_id: chatId };
  }

  async uploadFile(chatId: string, filename: string, contentBase64: string, subdir = "uploads"): Promise<string> {
    const rec = this.record(chatId);
    const name = filename.split(/[\\/]/).pop() ?? "";
    if (!name || name === "." || name === "..") throw new ApiError(400, "invalid filename", "invalid filename");
    const saved = `.codeagents/${subdir}/${name}`;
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
    this.record(chatId).attachments.set(attachment.attachment_id, {
      attachment,
      dataUrl: `data:${mime};base64,${base64}`,
    });
    return attachment;
  }

  attachmentUrl(chatId: string, attachmentId: string): string {
    return this.chats.get(chatId)?.attachments.get(attachmentId)?.dataUrl ?? "";
  }

  async fetchWorkspaceImage(): Promise<Blob> {
    throw new ApiError(404, "workspace_image_not_found", "Workspace image not found");
  }

  async fetchAttachment(chatId: string, attachmentId: string, signal: AbortSignal): Promise<Blob> {
    const url = this.attachmentUrl(chatId, attachmentId);
    if (!url) throw new ApiError(404, "attachment_not_found", "Attachment not found");
    return (await fetch(url, { signal })).blob();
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

  async startLocalModel(model: string): Promise<void> {
    if (!this.opts.managedLlama || !MOCK_MODELS.some((m) => m.provider === "llamacpp" && m.key === model)) {
      throw new Error(`No managed local model configured for '${model}'.`);
    }
    if (this.activeLlamaModel && this.activeLlamaModel !== model) {
      throw new ApiError(409, "busy", `Stop ${this.activeLlamaModel} before starting ${model}.`);
    }
    this.activeLlamaModel = model;
  }

  async stopLocalModel(model: string): Promise<void> {
    if (this.activeLlamaModel !== model) throw new Error(`Model ${model} was not stopped.`);
    this.activeLlamaModel = null;
  }

  async listProviders(health = false): Promise<ProviderInfo[]> {
    if (health) await new Promise((r) => setTimeout(r, this.opts.stepMs * 4));
    return mockProviders.map((p) => {
      const row = { ...p, models: [...p.models] };
      if (p.id === "llamacpp" && this.opts.managedLlama) {
        row.canStartLocal = true;
        row.activeModel = this.activeLlamaModel;
      }
      if (health) {
        row.healthy = p.id !== "llamacpp" || this.activeLlamaModel !== null;
        if (!row.healthy) row.error = "<urlopen error [Errno 61] Connection refused>";
      }
      return row;
    });
  }

  async setRunPermissions(chatId: string, runId: string, level: PermissionLevel): Promise<void> {
    const rec = this.record(chatId);
    if (!rec.running || rec.runId !== runId) throw new ApiError(409, "stale_run", "stale_run");
    if (rec.summary.mode !== "agent") throw new ApiError(400, "invalid_mode", "Only Agent runs have adjustable permissions");
    rec.permissionLevel = level;
    this.emit(chatId, { type: "permissions_changed", permission_level: level });
    if (level === "full_access" && rec.pendingDecision) await this.confirmTool(rec.pendingDecision.id, true);
  }

  async cancelRun(chatId: string, runId?: string): Promise<boolean> {
    const rec = this.record(chatId);
    if (runId !== undefined) {
      const index = rec.queued.findIndex((message) => message.runId === runId);
      if (index >= 0) {
        rec.queued.splice(index, 1);
        return true;
      }
      if (rec.runId !== runId) return false;
    }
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
    throw new DecisionClosedError("not_found", "decision_not_found");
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
    const previous = rec.previousEvents;
    const insidePrevious = previous.length > 0 && cursor >= (previous[0]?.seq ?? 0)
      && cursor < (previous.at(-1)?.seq ?? 0);
    const events = insidePrevious ? previous : rec.runEvents;
    if (!rec.running && !rec.runEvents.some((e) => (e.seq ?? 0) > cursor)) {
      return subscribe<RunEvent>([{ type: "idle", seq: rec.seq }], signal);
    }
    return subscribe(
      events.filter((e) => (e.seq ?? 0) > from),
      signal,
      rec.running && !insidePrevious ? rec.subscribers : undefined,
      (e) => e.type === "run_end" || e.type === "idle",
    );
  }

  sessionsStream(signal: AbortSignal): AsyncIterable<SessionsEvent> {
    return subscribe([{ type: "ping" }], signal, this.globalSubs);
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
      const approved = rec.permissionLevel === "full_access" || await new Promise<boolean>((resolve) => {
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

    if (text.includes("#stall")) {
      // A slow model that goes silent (core/loop/model_call.py): partial
      // text, the speed warning; the request is cancelled, its output
      // retracted and re-sent once; the retry stalls too and the run stops.
      const usage = { prompt_tokens: 21500, completion_tokens: 12, total_tokens: 21512, context_window: 32768 };
      if (!(await step({ type: "context_usage", ...usage, tokens_per_second: 4.2 }))) return;
      const slow =
        "Generation slowed to 4.2 tok/s (usually ~24 tok/s for mock-model). The Mac may be thermally " +
        "throttling, swapping, or running another model at the same time.";
      if (!(await step({ type: "notice", level: "warn", message: slow }))) return;
      for (const chunk of ["Сейчас ", "посмотрю…"]) {
        if (!(await step({ type: "delta", content: chunk }))) return;
      }
      const retract = { type: "retract", reason: "stalled", text: "Сейчас посмотрю…", thinking: "", tool_calls: 0 };
      if (!(await step(retract))) return;
      if (!(await step({ type: "notice", level: "warn", message: "Model stalled (no tokens for 120 s). Retrying once." }))) return;
      const stopped = "The model stalled twice in a row, so the run was stopped.";
      if (!(await step({ type: "notice", level: "error", message: stopped }))) return;
      if (!(await step({ type: "done", model: "mock-model", stop_reason: "stalled" }))) return;
      this.endRun(chatId, "error");
      return;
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
        tokens_per_second: 24.6,
        prompt_tokens_per_second: 410,
      }))
    )
      return;
    const stopReason = text.includes("#limit") ? "max_turns" : "completed";
    if (!(await step({ type: "done", model: "mock-model", stop_reason: stopReason }))) return;
    this.endRun(chatId, "completed", reply);
  }
}

export function createMockSessionsApi(options?: MockOptions): MockSessionsApi {
  return new MockSessionsApi(options);
}
