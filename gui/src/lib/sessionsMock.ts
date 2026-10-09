/**
 * In-memory implementation of ``SessionsApi`` (docs/api-sessions-v2.md).
 *
 * Two uses:
 * - tests drive it manually (``startRun`` / ``emit`` / ``endRun`` /
 *   ``dropStreams``) to exercise seq replay and reconnect bookkeeping;
 * - ``npm run dev`` with ``?mock=1`` (or ``VITE_MOCK=1``) runs scripted fake
 *   agent runs so the UI can be developed without the Python backend.
 */
import type { WireChat, WireMessage } from "./api";
import {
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
} from "./sessionsApi";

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
  private counter = 0;
  private failConnects = 0;
  private readonly opts: Required<Omit<MockOptions, "now">> & { now: () => Date };
  /** Every ``events(chatId, after)`` call, for assertions. */
  readonly connectLog: Array<{ chatId: string; after: number }> = [];

  constructor(options: MockOptions = {}) {
    this.opts = {
      autoRun: options.autoRun ?? false,
      stepMs: options.stepMs ?? 120,
      seed: options.seed ?? false,
      replayOverlap: options.replayOverlap ?? 0,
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
    if (!rec) throw new Error(`chat_not_found: ${chatId}`);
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
  startRun(chatId: string, userText: string, mode = "agent"): string {
    const rec = this.record(chatId);
    if (rec.running) throw new BusyError();
    const runId = this.id("r");
    rec.running = true;
    rec.runId = runId;
    rec.runEvents = [];
    this.appendMessage(rec, "user", userText);
    rec.summary = { ...rec.summary, inbox_unread: 0 };
    this.setStatus(rec, "running");
    this.emit(chatId, { type: "run_start", user_text: userText, mode, model: "mock-model" });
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

  deliverInbox(targetChatId: string, fromChatId: string, preview: string): void {
    const rec = this.record(targetChatId);
    rec.summary = { ...rec.summary, inbox_unread: rec.summary.inbox_unread + 1 };
    this.broadcast({ type: "inbox", chat_id: targetChatId, from_chat_id: fromChatId, preview });
  }

  private appendMessage(rec: ChatRecord, role: string, text: string): void {
    const index =
      rec.chat.messages.length === 0
        ? 0
        : Math.max(...rec.chat.messages.map((m) => m.index)) + 1;
    const msg: WireMessage = { role, index, content: [{ type: "text", text }] };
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
    const mode = body.mode || rec.summary.mode;
    rec.summary = {
      ...rec.summary,
      mode: normalizeMode(mode),
      last_model: body.model || rec.summary.last_model,
    };
    const runId = this.startRun(chatId, body.text, mode);
    if (this.opts.autoRun) void this.script(chatId, runId, body.text, mode);
    return { run_id: runId, chat_id: chatId };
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
    const from = Math.max(0, after - this.opts.replayOverlap);
    const replay = rec.runEvents.filter((e) => (e.seq ?? 0) > from);
    const sub: Subscriber<RunEvent> = {
      queue: [],
      wake: null,
      error: null,
      closed: false,
    };
    if (!rec.runEvents.some((e) => (e.seq ?? 0) > after) && !rec.running) {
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
  private async script(chatId: string, runId: string, text: string, mode: string): Promise<void> {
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

    if (!(await step({ type: "model_info", model: "mock-model" }))) return;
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
